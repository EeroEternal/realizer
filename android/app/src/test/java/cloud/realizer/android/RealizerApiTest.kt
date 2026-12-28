package cloud.realizer.android

import cloud.realizer.android.data.*
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RealizerApiTest {
    @Test
    fun compileScreenplayShotsMapsMovementLensAndDialogue() {
        val script = Screenplay(
            title = "雨夜电车",
            logline = "雨夜赶末班车",
            actors = mapOf(
                "林夏" to ScreenplayActor(appearance = "二十岁短发女孩", costume = "浅米色风衣")
            ),
            scenes = mapOf(
                "s1" to ScreenplayScene(title = "老街车站", setting = "深夜细雨青石板路")
            ),
            shots = listOf(
                ScreenplayShot(
                    scene = "s1",
                    cast = listOf("林夏"),
                    action = "撑伞小跑向电车",
                    outcome = "踏上车厢台阶",
                    lighting = "暖黄路灯与霓虹倒影",
                    movement = "缓慢推进",
                    lensMm = 38,
                    dialogue = listOf(ScreenplayDialogue(actor = "林夏", text = "等等我！"))
                )
            )
        )

        val compiled = RealizerApi.compileScreenplayShots(script, duration = 5)
        assertEquals(1, compiled.size)
        val shot = compiled.first()
        assertEquals("push", shot.movement)
        assertEquals(35, shot.lensMm)
        assertTrue(shot.prompt.contains("林夏，二十岁短发女孩，浅米色风衣"))
        assertTrue(shot.prompt.contains("林夏说：“等等我！”"))
        assertTrue(shot.prompt.contains("结尾：踏上车厢台阶"))
    }

    @Test
    fun resolveUrlHandlesRelativeAndAbsolute() {
        val api = RealizerApi()
        assertEquals(
            "https://realizer.cloud/api/showcase/media/a.mp4",
            api.resolveUrl("https://realizer.cloud/", "/api/showcase/media/a.mp4")
        )
        assertEquals(
            "https://cdn.example.com/v.mp4",
            api.resolveUrl("https://realizer.cloud", "https://cdn.example.com/v.mp4")
        )
    }

    @Test
    fun selectAutoModelPicksStandardForDialogueOrOrbit() {
        assertEquals(
            "MiniMax-H3",
            RealizerApi.selectAutoModel("她说：“你好”", 5, "", 50, false)
        )
        assertEquals(
            "MiniMax-H3",
            RealizerApi.selectAutoModel("风景航拍", 6, "orbit", 24, false)
        )
        assertEquals(
            "MiniMax-H3-Highspeed",
            RealizerApi.selectAutoModel("海浪拍打沙滩", 5, "push", 35, false)
        )
    }

    @Test
    fun sortByPinnedFloatsPinnedItemsInPinOrder() {
        val items = listOf("a", "b", "c", "d")
        val sorted = RealizerCatalog.sortByPinned(items, listOf("d", "b")) { it }
        assertEquals(listOf("d", "b", "a", "c"), sorted)
    }

    @Test
    fun buildPageItemsHandlesSmallAndLargePageCounts() {
        assertEquals(emptyList<PageToken>(), RealizerCatalog.buildPageItems(1, 1))
        assertEquals(
            listOf(
                PageToken.Number(1),
                PageToken.Number(2),
                PageToken.Number(3),
                PageToken.Number(4),
                PageToken.Number(5)
            ),
            RealizerCatalog.buildPageItems(3, 5)
        )
        assertEquals(
            listOf(
                PageToken.Number(1),
                PageToken.Ellipsis,
                PageToken.Number(4),
                PageToken.Number(5),
                PageToken.Number(6),
                PageToken.Ellipsis,
                PageToken.Number(10)
            ),
            RealizerCatalog.buildPageItems(5, 10)
        )
    }
}
