"""Session store and the turn loop.

One turn = user intent -> director decision -> H3 task -> clip -> last frame
written back into the world state. Only one generation is in flight per
session by default: the next shot is planned from the *finished* clip's last
frame, which is what makes prefetching safe instead of a continuity gamble.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

from .config import Settings
from .director import Director, build_director
from .h3 import H3Error, build_h3, clamp_plan
from .media import MediaError, extract_first_frame, extract_last_frame, frame_similarity
from .pricing import cost_from_usage, estimate_session_cost, estimate_shot_cost
from .world import Session, Shot, WorldState

PENDING = {"planned", "submitted", "running"}


def _same_intent(a: str, b: str) -> bool:
    """Loose match used to decide whether a speculative shot was guessed right."""
    def norm(text: str) -> str:
        return "".join(ch for ch in text.strip().lower() if ch.isalnum())

    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    return na == nb or (len(na) >= 2 and len(nb) >= 2 and (na in nb or nb in na))


class EngineError(RuntimeError):
    pass


class Store:
    """SQLite persistence for sessions and shots."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    auto_advance INTEGER NOT NULL DEFAULT 0,
                    prefetch INTEGER NOT NULL DEFAULT 0,
                    max_speculative INTEGER NOT NULL DEFAULT 1,
                    max_shots INTEGER NOT NULL DEFAULT 12,
                    state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shots (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    intent TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    storyboard_prompt TEXT,
                    status TEXT NOT NULL,
                    task_id TEXT,
                    clip_path TEXT,
                    last_frame_path TEXT,
                    first_frame_path TEXT,
                    seam_psnr REAL,
                    continuity_warning TEXT,
                    drift_note TEXT,
                    speculative INTEGER NOT NULL DEFAULT 0,
                    patch TEXT,
                    usage TEXT,
                    cost_usd REAL,
                    error TEXT,
                    created_at REAL NOT NULL,
                    finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS shots_session ON shots(session_id, idx);
                """
            )
            # Migrate databases created before these columns existed.
            existing = {row["name"] for row in self._conn.execute("PRAGMA table_info(shots)")}
            for column, decl in (
                ("first_frame_path", "TEXT"),
                ("storyboard_prompt", "TEXT"),
                ("seam_psnr", "REAL"),
                ("continuity_warning", "TEXT"),
                ("drift_note", "TEXT"),
                ("speculative", "INTEGER NOT NULL DEFAULT 0"),
                ("patch", "TEXT"),
                ("usage", "TEXT"),
                ("cost_usd", "REAL"),
            ):
                if column not in existing:
                    self._conn.execute(f"ALTER TABLE shots ADD COLUMN {column} {decl}")
            existing_sessions = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(sessions)")
            }
            for column, decl in (
                ("prefetch", "INTEGER NOT NULL DEFAULT 0"),
                ("max_speculative", "INTEGER NOT NULL DEFAULT 1"),
            ):
                if column not in existing_sessions:
                    self._conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} {decl}")

    def close(self) -> None:
        self._conn.close()

    # --- sessions ---------------------------------------------------------
    def create_session(self, session: Session) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO sessions (id, created_at, auto_advance, prefetch,"
                " max_speculative, max_shots, state) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session.id,
                    session.created_at,
                    int(session.auto_advance),
                    int(session.prefetch),
                    session.max_speculative,
                    session.max_shots,
                    session.state.model_dump_json(),
                ),
            )

    def update_session(self, session: Session) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE sessions SET auto_advance = ?, prefetch = ?, max_speculative = ?,"
                " max_shots = ?, state = ? WHERE id = ?",
                (
                    int(session.auto_advance),
                    int(session.prefetch),
                    session.max_speculative,
                    session.max_shots,
                    session.state.model_dump_json(),
                    session.id,
                ),
            )

    def get_session(self, session_id: str) -> Session | None:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return self._session_from_row(row) if row else None

    def list_sessions(self) -> list[Session]:
        rows = self._conn.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
        return [self._session_from_row(row) for row in rows]

    @staticmethod
    def _session_from_row(row: sqlite3.Row) -> Session:
        return Session(
            id=row["id"],
            created_at=row["created_at"],
            auto_advance=bool(row["auto_advance"]),
            prefetch=bool(row["prefetch"]),
            max_speculative=row["max_speculative"],
            max_shots=row["max_shots"],
            state=WorldState.model_validate_json(row["state"]),
        )

    # --- shots ------------------------------------------------------------
    def add_shot(self, shot: Shot) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO shots (id, session_id, idx, intent, plan, storyboard_prompt,"
                " status, task_id,"
                " clip_path, last_frame_path, first_frame_path, seam_psnr,"
                " continuity_warning, drift_note, speculative, patch, usage, cost_usd,"
                " error, created_at, finished_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    shot.id,
                    shot.session_id,
                    shot.index,
                    shot.intent,
                    shot.plan.model_dump_json(),
                    shot.storyboard_prompt,
                    shot.status,
                    shot.task_id,
                    shot.clip_path,
                    shot.last_frame_path,
                    shot.first_frame_path,
                    shot.seam_psnr,
                    shot.continuity_warning,
                    shot.drift_note,
                    int(shot.speculative),
                    shot.patch.model_dump_json() if shot.patch else None,
                    json.dumps(shot.usage) if shot.usage else None,
                    shot.cost_usd,
                    shot.error,
                    shot.created_at,
                    shot.finished_at,
                ),
            )

    def update_shot(self, shot: Shot) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE shots SET status = ?, task_id = ?, clip_path = ?, last_frame_path = ?,"
                " first_frame_path = ?, storyboard_prompt = ?, seam_psnr = ?, continuity_warning = ?, drift_note = ?,"
                " speculative = ?, patch = ?, usage = ?, cost_usd = ?, error = ?,"
                " finished_at = ? WHERE id = ?",
                (
                    shot.status,
                    shot.task_id,
                    shot.clip_path,
                    shot.last_frame_path,
                    shot.first_frame_path,
                    shot.storyboard_prompt,
                    shot.seam_psnr,
                    shot.continuity_warning,
                    shot.drift_note,
                    int(shot.speculative),
                    shot.patch.model_dump_json() if shot.patch else None,
                    json.dumps(shot.usage) if shot.usage else None,
                    shot.cost_usd,
                    shot.error,
                    shot.finished_at,
                    shot.id,
                ),
            )

    def get_shot(self, shot_id: str) -> Shot | None:
        row = self._conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,)).fetchone()
        return self._shot_from_row(row) if row else None

    def list_shots(self, session_id: str) -> list[Shot]:
        rows = self._conn.execute(
            "SELECT * FROM shots WHERE session_id = ? ORDER BY idx ASC", (session_id,)
        ).fetchall()
        return [self._shot_from_row(row) for row in rows]

    @staticmethod
    def _shot_from_row(row: sqlite3.Row) -> Shot:
        return Shot(
            id=row["id"],
            session_id=row["session_id"],
            index=row["idx"],
            intent=row["intent"],
            plan=json.loads(row["plan"]),
            storyboard_prompt=row["storyboard_prompt"],
            status=row["status"],
            task_id=row["task_id"],
            clip_path=row["clip_path"],
            last_frame_path=row["last_frame_path"],
            first_frame_path=row["first_frame_path"],
            seam_psnr=row["seam_psnr"],
            continuity_warning=row["continuity_warning"],
            drift_note=row["drift_note"],
            speculative=bool(row["speculative"]),
            patch=json.loads(row["patch"]) if row["patch"] else None,
            usage=json.loads(row["usage"]) if row["usage"] else None,
            cost_usd=row["cost_usd"],
            error=row["error"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )


class Engine:
    def __init__(
        self,
        settings: Settings,
        store: Store | None = None,
        director: Director | None = None,
        h3=None,
    ) -> None:
        self.settings = settings
        self.store = store or Store(settings.db_path)
        self.director = director or build_director(settings)
        self.h3 = h3 or build_h3(settings)
        self._tasks: set[asyncio.Task] = set()
        self._tracked: set[str] = set()

    def _track(self, shot_id: str) -> None:
        self._tracked.add(shot_id)

    def spawn(self, coro, shot_id: str | None = None) -> asyncio.Task:
        """Run a coroutine in the background without losing its reference."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        if shot_id:
            self._tracked.add(shot_id)

        def _done(t: asyncio.Task) -> None:
            self._tasks.discard(t)
            if shot_id:
                self._tracked.discard(shot_id)

        task.add_done_callback(_done)
        return task

    async def aclose(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await self.h3.aclose()
        self.store.close()

    # --- sessions ---------------------------------------------------------
    def new_session(
        self,
        location: str,
        *,
        style: str | None = None,
        time_of_day: str | None = None,
        weather: str | None = None,
        auto_advance: bool = False,
        prefetch: bool = False,
        max_speculative: int = 1,
        max_shots: int = 12,
    ) -> Session:
        if not location.strip():
            raise EngineError("location is required")
        state = WorldState(location=location.strip())
        if style:
            state.continuity.style = style
        if time_of_day:
            state.time_of_day = time_of_day
        if weather:
            state.weather = weather
        session = Session(
            state=state,
            auto_advance=auto_advance,
            prefetch=prefetch,
            max_speculative=max(0, max_speculative),
            max_shots=max_shots,
        )
        self.store.create_session(session)
        return session

    def get(self, session_id: str) -> tuple[Session, list[Shot]]:
        session = self.store.get_session(session_id)
        if session is None:
            raise EngineError(f"unknown session {session_id}")
        return session, self.store.list_shots(session_id)

    def set_auto_advance(self, session_id: str, enabled: bool) -> Session:
        session, _ = self.get(session_id)
        session.auto_advance = enabled
        self.store.update_session(session)
        return session

    def set_prefetch(self, session_id: str, enabled: bool) -> Session:
        session, _ = self.get(session_id)
        session.prefetch = enabled
        self.store.update_session(session)
        return session

    def estimated_cost(self, session_id: str) -> float:
        _, shots = self.get(session_id)
        return estimate_session_cost(shots, self.settings)

    # --- turns ------------------------------------------------------------
    def _try_adopt(self, session: Session, shots: list[Shot], intent: str) -> Shot | None:
        """Turn a speculative shot into the real one when the guess was right."""
        for shot in shots:
            if not shot.speculative or shot.status == "superseded":
                continue
            if shot.status not in PENDING and shot.status != "ready":
                continue
            if not _same_intent(shot.intent, intent):
                continue
            shot.speculative = False
            shot.intent = intent
            if shot.patch is not None:
                shot.patch.apply(session.state)
            session.state.touch()
            if shot.status == "ready" and shot.last_frame_path:
                session.state.continuity.last_clip = shot.clip_path
                session.state.continuity.last_frame = shot.last_frame_path
            self.store.update_shot(shot)
            self.store.update_session(session)
            return shot
        return None

    def _supersede_speculative(self, shots: list[Shot]) -> None:
        """Discard guesses the user did not ask for.

        The remote task keeps running and may still be billed; we simply stop
        using its result.
        """
        for shot in shots:
            if shot.speculative and shot.status != "superseded":
                shot.status = "superseded"
                shot.finished_at = time.time()
                self.store.update_shot(shot)

    async def act(self, session_id: str, intent: str, *, speculative: bool = False) -> Shot:
        session, shots = self.get(session_id)

        if not speculative:
            adopted = self._try_adopt(session, shots, intent)
            if adopted is not None:
                return adopted
            self._supersede_speculative(shots)

        pending = [s for s in shots if s.status in PENDING and not s.speculative]
        if len(pending) >= self.settings.max_pending_shots:
            # A pending shot nobody is polling means an earlier process died
            # mid-generation. Re-attach instead of locking the session forever.
            untracked = [s for s in pending if s.id not in self._tracked]
            for shot in untracked:
                self.spawn(self.run_shot(shot.id), shot.id)
            detail = (
                " re-attached to it; try again in a moment"
                if untracked
                else ""
            )
            raise EngineError(
                f"{len(pending)} generation(s) already in flight; wait for them to finish{detail}"
            )
        if speculative:
            live = [s for s in shots if s.speculative and s.status != "superseded"]
            if len(live) >= session.max_speculative:
                raise EngineError("a speculative shot is already in flight")
        real = [s for s in shots if not s.speculative and s.status != "superseded"]
        if len(real) >= session.max_shots:
            raise EngineError(f"session reached its cap of {session.max_shots} shots")

        decision = await self.director.decide(session.state, intent)
        plan = clamp_plan(decision.plan, self.settings)
        if decision.warning:
            plan.rationale = f"{plan.rationale} [{decision.warning}]".strip()

        # Budget guard runs before anything is submitted, so a refused turn
        # costs nothing and leaves the world state untouched.
        cost = estimate_shot_cost(plan, self.settings)
        if self.settings.budget_usd > 0:
            spent = estimate_session_cost(shots, self.settings)
            if spent + cost > self.settings.budget_usd + 1e-9:
                raise EngineError(
                    f"budget guard: about ${spent:.2f} spent + ${cost:.2f} for this shot "
                    f"exceeds REALIZER_BUDGET_USD=${self.settings.budget_usd:.2f}"
                )

        shot = Shot(
            session_id=session_id,
            index=len(shots),
            intent=intent,
            plan=plan,
            storyboard_prompt=decision.storyboard_prompt or plan.prompt,
            status="planned",
            speculative=speculative,
            patch=decision.patch if speculative else None,
        )
        if not speculative:
            decision.patch.apply(session.state)
            session.state.touch()

        try:
            shot.task_id = await self.h3.create(plan)
            shot.status = "submitted"
        except H3Error as exc:
            shot.status = "failed"
            shot.error = str(exc)
            shot.finished_at = time.time()
        self.store.add_shot(shot)
        self.store.update_session(session)
        return shot

    async def submit_plan(
        self,
        session_id: str,
        plan: ShotPlan,
        *,
        intent: str = "",
    ) -> Shot:
        """Submit an already-compiled ShotPlan (e.g. from Cinema Studio / Context IR)."""
        session, shots = self.get(session_id)
        self._supersede_speculative(shots)

        pending = [s for s in shots if s.status in PENDING and not s.speculative]
        if len(pending) >= self.settings.max_pending_shots:
            untracked = [s for s in pending if s.id not in self._tracked]
            for shot in untracked:
                self.spawn(self.run_shot(shot.id), shot.id)
            detail = " re-attached to it; try again in a moment" if untracked else ""
            raise EngineError(
                f"{len(pending)} generation(s) already in flight; wait for them to finish{detail}"
            )
        real = [s for s in shots if not s.speculative and s.status != "superseded"]
        if len(real) >= session.max_shots:
            raise EngineError(f"session reached its cap of {session.max_shots} shots")

        clamped = clamp_plan(plan, self.settings)
        if (
            clamped.mode == "i2v"
            and not clamped.first_frame
            and session.state.last_frame_path
        ):
            clamped.first_frame = session.state.last_frame_path

        cost = estimate_shot_cost(clamped, self.settings)
        if self.settings.budget_usd > 0:
            spent = estimate_session_cost(shots, self.settings)
            if spent + cost > self.settings.budget_usd + 1e-9:
                raise EngineError(
                    f"budget guard: about ${spent:.2f} spent + ${cost:.2f} for this shot "
                    f"exceeds REALIZER_BUDGET_USD=${self.settings.budget_usd:.2f}"
                )

        shot = Shot(
            session_id=session_id,
            index=len(shots),
            intent=intent or clamped.prompt[:200],
            plan=clamped,
            storyboard_prompt=clamped.prompt,
            status="planned",
        )
        session.state.touch()

        try:
            shot.task_id = await self.h3.create(clamped)
            shot.status = "submitted"
        except H3Error as exc:
            shot.status = "failed"
            shot.error = str(exc)
            shot.finished_at = time.time()
        self.store.add_shot(shot)
        self.store.update_session(session)
        return shot

    async def run_shot(self, shot_id: str) -> Shot:
        shot = self.store.get_shot(shot_id)
        if shot is None:
            raise EngineError(f"unknown shot {shot_id}")
        if shot.status not in PENDING or not shot.task_id:
            return shot

        shot.status = "running"
        self.store.update_shot(shot)

        def _on_update(info) -> None:
            if info.status == "running" and shot.status != "running":
                shot.status = "running"
                self.store.update_shot(shot)

        try:
            info = await self.h3.wait(shot.task_id, on_update=_on_update)
            fresh = self.store.get_shot(shot.id)
            if fresh is not None and fresh.status not in PENDING:
                # Superseded while we were polling. The remote task may still
                # finish and be billed; we just stop using its result.
                return fresh
            clip = await self.h3.download(
                info.url, self.settings.clips_dir / f"{shot.id}.mp4"
            )
            frame = extract_last_frame(clip, self.settings.frames_dir / f"{shot.id}.jpg")
            first = extract_first_frame(clip, self.settings.frames_dir / f"{shot.id}_first.jpg")
        except Exception as exc:  # a network blip must not kill the session
            shot.status = "failed"
            shot.error = str(exc)
            shot.finished_at = time.time()
            self.store.update_shot(shot)
            return shot

        fresh = self.store.get_shot(shot.id)
        if fresh is not None and fresh.status not in PENDING:
            return fresh
        if fresh is not None:
            shot = fresh  # adoption may have flipped `speculative` and `intent`

        shot.clip_path = str(clip)
        shot.last_frame_path = str(frame)
        shot.first_frame_path = str(first)
        shot.usage = info.usage
        shot.cost_usd = cost_from_usage(info.usage, self.settings, info.resolution)

        # Continuity probe: an i2v clip must open on the frame it was given.
        source = shot.plan.first_frame
        if source and Path(source).exists():
            seam = frame_similarity(source, first)
            shot.seam_psnr = seam
            if seam is not None and seam < self.settings.seam_psnr_warn:
                shot.continuity_warning = (
                    f"this clip does not open on the previous clip's last frame "
                    f"(PSNR {seam:.1f} dB < {self.settings.seam_psnr_warn:.0f} dB)"
                )

        shot.status = "ready"
        shot.finished_at = time.time()
        self.store.update_shot(shot)

        # A speculative clip stays out of the world until the user adopts it.
        if not shot.speculative:
            session = self.store.get_session(shot.session_id)
            if session is not None:
                session.state.continuity.last_clip = str(clip)
                session.state.continuity.last_frame = str(frame)
                self.store.update_session(session)
            if self.settings.llm_drift_check:
                self.spawn(self._drift_check(shot.id, str(frame)))
        return shot

    async def _drift_check(self, shot_id: str, frame: str) -> None:
        """Ask the director whether the new frame contradicts the world state."""
        try:
            shot = self.store.get_shot(shot_id)
            session = self.store.get_session(shot.session_id) if shot else None
            if shot is None or session is None:
                return
            note = await self.director.check_drift(session.state, frame)
            if note:
                shot.drift_note = note
                self.store.update_shot(shot)
        except Exception:  # a drift check must never break a turn
            return

    async def act_and_run(self, session_id: str, intent: str) -> Shot:
        shot = await self.act(session_id, intent)
        if shot.status in PENDING:
            shot = await self.run_shot(shot.id)
        return shot

    async def retry_shot(self, shot_id: str) -> Shot:
        """Re-poll an already submitted task.

        Never creates a new task, so a download that died after a successful
        generation does not cost a second generation.
        """
        shot = self.store.get_shot(shot_id)
        if shot is None:
            raise EngineError(f"unknown shot {shot_id}")
        if not shot.task_id:
            raise EngineError("this shot was never submitted; send a new intent instead")
        if shot.status == "ready":
            return shot
        shot.status = "running"
        shot.error = None
        shot.finished_at = None
        self.store.update_shot(shot)
        return await self.run_shot(shot_id)

    async def resume_pending(self) -> list[str]:
        """Re-attach to shots left in flight by a previous process.

        Without this a crashed run leaves a shot in `running` forever, and with
        one in-flight generation allowed per session the whole session stays
        locked.
        """
        resumed: list[str] = []
        for session in self.store.list_sessions():
            for shot in self.store.list_shots(session.id):
                if shot.status in PENDING and shot.task_id:
                    self.spawn(self.run_shot(shot.id), shot.id)
                    resumed.append(shot.id)
        return resumed

    async def advance(self, session_id: str, intent: str = "继续前进") -> Shot | None:
        """Generate the next shot when a session is set to auto-advance."""
        session, shots = self.get(session_id)
        if not session.auto_advance:
            return None
        if any(s.status in PENDING for s in shots):
            return None
        if any(s.speculative and s.status != "superseded" for s in shots):
            return None
        real = [s for s in shots if not s.speculative and s.status != "superseded"]
        if not real or real[-1].status != "ready":
            return None
        if len(real) >= session.max_shots:
            return None
        try:
            return await self.act(session_id, intent)
        except EngineError:
            return None

    async def prefetch(self, session_id: str) -> Shot | None:
        """Guess the next intent and generate it before the user asks.

        The guess never touches the world state. If the user's next intent
        matches, the clip is adopted instantly; otherwise it is superseded and
        the wasted generation is the price of the speculation.
        """
        session, shots = self.get(session_id)
        if not session.prefetch or session.max_speculative <= 0:
            return None
        if any(s.status in PENDING for s in shots):
            return None
        if any(s.speculative and s.status != "superseded" for s in shots):
            return None
        real = [s for s in shots if not s.speculative and s.status != "superseded"]
        if not real or real[-1].status != "ready":
            return None
        if len(real) >= session.max_shots:
            return None
        try:
            intent = await self.director.predict(session.state)
        except Exception:
            intent = "继续前进"
        try:
            return await self.act(session_id, intent, speculative=True)
        except EngineError:
            return None

    async def auto_advance_loop(self, interval: float = 2.0) -> None:
        while True:
            try:
                for session in self.store.list_sessions():
                    shot = await self.advance(session.id)
                    if shot is None:
                        shot = await self.prefetch(session.id)
                    if shot is not None and shot.status in PENDING:
                        self.spawn(self.run_shot(shot.id), shot.id)
            except asyncio.CancelledError:
                raise
            except Exception:  # a bad session must not kill the loop
                pass
            await asyncio.sleep(interval)
