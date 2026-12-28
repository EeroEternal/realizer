package cloud.realizer.android

import cloud.realizer.android.data.FilmFilter
import cloud.realizer.android.data.ShowcaseResponse
import cloud.realizer.android.ui.RealizerUiState
import com.google.gson.Gson
import org.junit.Assert.assertEquals
import org.junit.Test

class CollectionTest {
    @Test
    fun publishedCollectionsRespectSearchPinsAndPagination() {
        val catalog = Gson().fromJson(
            """{"videos":[
              {"id":"a","title":"车窗","collection":" 茶未凉 "},
              {"id":"b","title":"胡同","collection":"茶未凉"},
              {"id":"c","title":"胡同"},
              {"id":"d","title":"车窗","collection":"其他"}
            ]}""", ShowcaseResponse::class.java
        )
        val state = RealizerUiState(
            showcase = catalog.videos,
            filmFilter = FilmFilter.Collection("茶未凉"),
            pinnedKeys = listOf("c", "b"),
            pageSize = 1
        )
        assertEquals(2, state.showcaseTotalPages)
        assertEquals("b", state.pagedShowcase.single().id)
        assertEquals("a", state.copy(currentPage = 2).pagedShowcase.single().id)
        assertEquals("b", state.copy(searchQuery = "胡同").filteredShowcase.single().id)
        assertEquals(4, state.copy(filmFilter = FilmFilter.ALL).filteredShowcase.size)
        assertEquals(listOf("c", "b"), state.copy(filmFilter = FilmFilter.PINS).filteredShowcase.map { it.id })
    }
}
