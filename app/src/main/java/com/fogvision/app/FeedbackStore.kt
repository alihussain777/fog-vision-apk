package com.fogvision.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class FeedbackEntry(
    val timestamp: String,
    val rating: Int,
    val category: String,
    val message: String,
    val contact: String
)

/**
 * 100% offline local feedback storage. Entries are saved in app-private storage as JSON
 * and can also be shared anytime via Android Share Sheet without needing INTERNET permission.
 */
object FeedbackStore {
    private const val FILE_NAME = "fog_vision_feedback.json"

    fun save(ctx: Context, rating: Int, category: String, message: String, contact: String): FeedbackEntry {
        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date())
        val entry = FeedbackEntry(ts, rating, category, message.trim(), contact.trim())

        val arr = readJsonArray(ctx)
        val obj = JSONObject().apply {
            put("timestamp", entry.timestamp)
            put("rating", entry.rating)
            put("category", entry.category)
            put("message", entry.message)
            put("contact", entry.contact)
        }
        arr.put(obj)
        File(ctx.filesDir, FILE_NAME).writeText(arr.toString(2))
        return entry
    }

    fun loadAll(ctx: Context): List<FeedbackEntry> {
        val arr = readJsonArray(ctx)
        val list = ArrayList<FeedbackEntry>(arr.length())
        for (i in arr.length() - 1 downTo 0) {
            val o = arr.optJSONObject(i) ?: continue
            list.add(
                FeedbackEntry(
                    timestamp = o.optString("timestamp"),
                    rating = o.optInt("rating", 5),
                    category = o.optString("category", "General"),
                    message = o.optString("message"),
                    contact = o.optString("contact")
                )
            )
        }
        return list
    }

    fun count(ctx: Context): Int = readJsonArray(ctx).length()

    fun formatForShare(entry: FeedbackEntry): String = buildString {
        appendLine("Fog Vision Feedback")
        appendLine("Rating: ${entry.rating}/5")
        appendLine("Category: ${entry.category}")
        appendLine("Time: ${entry.timestamp}")
        if (entry.contact.isNotEmpty()) appendLine("Contact: ${entry.contact}")
        appendLine()
        appendLine(entry.message)
    }

    private fun readJsonArray(ctx: Context): JSONArray {
        val f = File(ctx.filesDir, FILE_NAME)
        if (!f.exists()) return JSONArray()
        return try {
            JSONArray(f.readText())
        } catch (_: Exception) {
            JSONArray()
        }
    }
}
