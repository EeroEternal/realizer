# Storyboard Templates

## 1. Scene breakdown table

| Scene | Heading | Location | Time | Weather | Characters | Objective | Beats | Exit state |
|---|---|---|---|---|---|---|---|---|
| S1 | 出租屋·夜 | small rented room | night | rain | wang_miao | find the letter | door opens → she reads it → reaction | she sits still, letter in hand |

## 2. Shot list table

| Shot | Scene | Beat | Function | Size | Angle / Lens | Camera | Blocking & action | Dialogue | Duration | Continuity |
|---|---|---|---|---|---|---|---|---|---|---|
| shot_1 | S1 | door opens | establish + inciting detail | WS | eye-level, 35mm | locked-off | Wang Miao enters frame-left, stops at table | — | 5s | hard_cut |
| shot_2 | S1 | she reads the letter | reveal + reaction | MCU | eye-level, 50mm | slow push-in | she picks up letter, reads, hands tremble | — | 7s | continue_previous |
| shot_3 | S1 | her eyes lift | emotional turn | CU | eye-level, 85mm | static | eyes lift from page toward window | — | 4s | continue_previous |

## 3. Storyboard card

```markdown
### shot_2 — She reads the letter

- Scene: S1 出租屋·夜
- Function: reveal the letter; show the first crack in her composure
- Size / angle / lens: MCU, eye-level, 50mm, shallow depth of field
- Composition: subject center-right, letter in lower-left foreground, window edge frame-left
- Blocking: starts seated at table facing left; lifts letter from table to reading height; ends holding it with both hands
- Performance: eyes track the page; jaw tightens; fingers begin to tremble on "the word"
- Camera: slow dolly-in about one step over 7s, ending on MCU
- Lighting: warm desk lamp camera-left, cool rain-blue window light from left background
- Sound: rain on glass, paper rustle, distant traffic; no music
- Dialogue: (none)
- Screen text: none
- Duration: 7s
- Continuity: continue_previous (first frame = shot_1 end frame)
- End state: letter held at chest height, eyes fixed on page, still seated
- Risks: paper text illegible (post-production overlay); trembling hands may warp — keep hands still if needed
```

## 4. Continuity ledger

| Shot | Mode | From shot | Start state (inherited) | End state (to next) | Eyeline / screen direction | Costume / prop state | Light / weather |
|---|---|---|---|---|---|---|---|
| shot_1 | hard_cut | — | — | standing by table, facing right | — | coat wet from rain | lamp on, rain |
| shot_2 | continue_previous | shot_1 | standing by table, reaching down | seated, letter held | facing left, looking down | coat still on | same |
| shot_3 | continue_previous | shot_2 | seated, eyes on letter | eyes lifted toward window-left | eyeline moves up-left | letter in both hands | same |

## 5. JSON shape (when a structured handoff is requested)

```json
{
  "title": "string",
  "logline": "string",
  "characters": [
    {
      "id": "wang_miao",
      "name": "王邈",
      "gender": "female",
      "age": "around 30",
      "appearance": "族裔/国籍与肤色，脸型、发型、体态等",
      "costume": "string",
      "notes": "string"
    }
  ],
  "scenes": [
    {
      "heading": "出租屋·夜",
      "location": "string",
      "time_of_day": "night",
      "weather": "string",
      "style": "string",
      "objects": ["string"],
      "shots": [
        {
          "id": "shot_1",
          "beat": "string",
          "characters": ["wang_miao"],
          "duration": 6,
          "dialogue": ["string"],
          "screen_text": ["string"],
          "shot_design": "size, angle, composition, camera, blocking, lighting, sound",
          "prompt_brief": "one-paragraph model-independent brief",
          "continuity": "hard_cut",
          "from_shot": null,
          "allow_static": false
        }
      ]
    }
  ]
}
```

Field notes:

- `characters` in shots must reference character `id`s from the top-level list.
- Every character's `appearance` must begin with ethnicity/nationality and skin
  tone (e.g. `中国东亚女性，肤色偏白，……`); this is mandatory for all
  characters, including photo-only, screen-only, voice-only, and background
  characters. Do not leave it blank or give it only to the lead.
- `from_shot` is required only for `continuity: "from_shot"` and must reference an earlier shot `id`.
- `dialogue` and `screen_text` are verbatim; never translate or paraphrase.
- `shot_design` is free-form but should cover size, angle/lens, composition, camera, blocking, performance, light, sound.
- `prompt_brief` is the handoff summary for `universal-cinematic-video-prompting`, not a final model prompt.
- `allow_static` is true only for an intentional locked-off insert.

## 6. Worked example (script excerpt → shots)

Source excerpt:

> 雨夜，王邈推门进屋，脱下湿外套。桌上有一封没有署名的信。她拆开，读到一半，手停住了。窗外的雨声忽然变大。

| Shot | Beat | Function | Size | Camera | Action | Duration | Continuity |
|---|---|---|---|---|---|---|---|
| shot_1 | Wang Miao enters and removes her wet coat | establish room, character, weather | MWS | eye-level, slow pan right with her | enters frame-left, hangs coat on chair, crosses to table | 7s | hard_cut |
| shot_2 | She notices the envelope | reveal prop | Insert CU | static, top-down | hand reaches in, lifts envelope | 4s | continue_previous |
| shot_3 | She unfolds and reads the letter | advance + turn | MCU | slow push-in | seated, unfolds paper, eyes scan lines, hands stop | 8s | continue_previous |
| shot_4 | Rain intensifies; her reaction | emotional beat | CU | static | eyes lift toward window, breath catches | 4s | continue_previous |

Handoff note: pass the letter as "unmarked white envelope, slightly damp" and the room layout ("door frame-left, table center-right, window back-left") to every shot that needs them.
