package cloud.realizer.android.data

import android.content.Context
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken

class LocalStore(context: Context) {
    private val prefs = context.getSharedPreferences("realizer_android_v1", Context.MODE_PRIVATE)
    private val gson = Gson()

    fun loadSettings(): AppSettings {
        val raw = prefs.getString(KEY_SETTINGS, null) ?: return AppSettings()
        return try {
            gson.fromJson(raw, AppSettings::class.java) ?: AppSettings()
        } catch (_: Exception) {
            AppSettings()
        }
    }

    fun saveSettings(settings: AppSettings) {
        prefs.edit().putString(KEY_SETTINGS, gson.toJson(settings)).apply()
    }

    fun loadJobs(): List<CreationJob> {
        val raw = prefs.getString(KEY_JOBS, null) ?: return emptyList()
        return try {
            val type = object : TypeToken<List<CreationJob>>() {}.type
            gson.fromJson<List<CreationJob>>(raw, type) ?: emptyList()
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun saveJobs(jobs: List<CreationJob>) {
        prefs.edit().putString(KEY_JOBS, gson.toJson(jobs.take(80))).apply()
    }

    fun loadPinnedKeys(): List<String> {
        val raw = prefs.getString(KEY_PINS, null) ?: return emptyList()
        return try {
            val type = object : TypeToken<List<String>>() {}.type
            gson.fromJson<List<String>>(raw, type)?.filter { it.isNotBlank() } ?: emptyList()
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun savePinnedKeys(keys: List<String>) {
        prefs.edit().putString(KEY_PINS, gson.toJson(keys.distinct())).apply()
    }

    fun loadPageSize(): Int {
        val v = prefs.getInt(KEY_PAGE_SIZE, 24)
        return if (v in RealizerCatalog.pageSizes) v else 24
    }

    fun savePageSize(size: Int) {
        if (size in RealizerCatalog.pageSizes) {
            prefs.edit().putInt(KEY_PAGE_SIZE, size).apply()
        }
    }

    companion object {
        private const val KEY_SETTINGS = "settings_json"
        private const val KEY_JOBS = "jobs_json"
        private const val KEY_PINS = "pins_json"
        private const val KEY_PAGE_SIZE = "page_size"
    }
}
