package com.fogvision.app

import android.content.Context
import kotlin.math.roundToInt

data class FogParams(
    var omega: Float = 0.88f,
    var cgain: Float = 5.0f,
    var flat: Float = 0.55f,
    var expo: Float = 1.25f,
    var gam: Float = 0.85f,
    var nr: Float = 0.40f,
    var dn: Float = 0.55f,
    var edge: Float = 0.0f,
    var mono: Float = 0.0f,
    var toon: Float = 0.0f,
    var levels: Float = 5.0f,
    var ink: Float = 0.90f,
    var abst: Float = 0.55f
) {
    fun copyFrom(other: FogParams) {
        omega = other.omega
        cgain = other.cgain
        flat = other.flat
        expo = other.expo
        gam = other.gam
        nr = other.nr
        dn = other.dn
        edge = other.edge
        mono = other.mono
        toon = other.toon
        levels = other.levels
        ink = other.ink
        abst = other.abst
    }

    fun get(key: String): Float = when (key) {
        "omega" -> omega
        "cgain" -> cgain
        "flat" -> flat
        "expo" -> expo
        "gam" -> gam
        "nr" -> nr
        "dn" -> dn
        "edge" -> edge
        "mono" -> mono
        "toon" -> toon
        "levels" -> levels
        "ink" -> ink
        "abst" -> abst
        else -> 0f
    }

    fun set(key: String, value: Float) {
        when (key) {
            "omega" -> omega = value
            "cgain" -> cgain = value
            "flat" -> flat = value
            "expo" -> expo = value
            "gam" -> gam = value
            "nr" -> nr = value
            "dn" -> dn = value
            "edge" -> edge = value
            "mono" -> mono = value
            "toon" -> toon = value
            "levels" -> levels = value
            "ink" -> ink = value
            "abst" -> abst = value
        }
    }

    data class Spec(
        val key: String,
        val label: String,
        val min: Float,
        val max: Float,
        val step: Float
    )

    companion object {
        val SPECS = listOf(
            Spec("omega", "Haze removal (omega)", 0f, 1f, 0.01f),
            Spec("cgain", "Max contrast gain", 1f, 10f, 0.1f),
            Spec("flat", "Flatten brightness", 0f, 1f, 0.01f),
            Spec("expo", "Exposure", 0.5f, 3f, 0.01f),
            Spec("gam", "Gamma", 0.4f, 1.6f, 0.01f),
            Spec("nr", "Temporal denoise", 0f, 0.95f, 0.01f),
            Spec("dn", "Spatial denoise", 0f, 1f, 0.01f),
            Spec("edge", "Lane / edge highlight", 0f, 1f, 0.01f),
            Spec("mono", "Monochrome", 0f, 1f, 0.01f),
            Spec("toon", "Cartoon mode (0/1)", 0f, 1f, 1f),
            Spec("levels", "Cartoon tone levels", 2f, 10f, 1f),
            Spec("ink", "Cartoon outline", 0f, 1f, 0.01f),
            Spec("abst", "Cartoon smoothing", 0f, 1f, 0.01f)
        )

        fun preset(id: String): FogParams = when (id) {
            "light" -> FogParams(
                omega = 0.60f, cgain = 2.5f, flat = 0.30f, expo = 1.10f,
                gam = 0.95f, nr = 0.30f, dn = 0.30f, edge = 0f, mono = 0f
            )
            "dense" -> FogParams(
                omega = 0.88f, cgain = 5.0f, flat = 0.55f, expo = 1.25f,
                gam = 0.85f, nr = 0.40f, dn = 0.55f, edge = 0f, mono = 0f
            )
            "lane" -> FogParams(
                omega = 0.88f, cgain = 6.0f, flat = 0.60f, expo = 1.20f,
                gam = 0.85f, nr = 0.45f, dn = 0.65f, edge = 0.85f, mono = 1f
            )
            "night" -> FogParams(
                omega = 0.30f, cgain = 3.0f, flat = 0.70f, expo = 1.80f,
                gam = 0.70f, nr = 0.50f, dn = 0.70f, edge = 0f, mono = 0f
            )
            "toon" -> FogParams(
                omega = 0.88f, cgain = 4.0f, flat = 0.60f, expo = 1.20f,
                gam = 0.85f, nr = 0.60f, dn = 0.60f, edge = 0.75f, mono = 0f,
                toon = 1f, levels = 5f, ink = 0.90f, abst = 0.55f
            )
            "off" -> FogParams(
                omega = 0f, cgain = 1f, flat = 0f, expo = 1f,
                gam = 1f, nr = 0f, dn = 0f, edge = 0f, mono = 0f
            )
            else -> preset("dense")
        }
    }
}

data class DetectorConfig(
    var enabled: Boolean = true,
    var dangerDistanceMeters: Float = 20f,
    var distanceCalibration: Float = 1.0f,
    var minConfidence: Float = 0.28f,
    var highAccuracyModel: Boolean = true,   // true = Lite2 (best), false = Lite0 (fast)
    var detectNonVehicles: Boolean = true,   // people, bikes, cycles
    var dehazeBeforeAi: Boolean = true,      // fast fog stretch for AI input
    var showDistanceLabel: Boolean = true,
    var zoomScanEnabled: Boolean = true      // alternating 2x center crop for far cars
)

object AppPrefs {
    private const val PREF_NAME = "fog_vision_prefs"

    fun loadPreset(ctx: Context): String =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString("preset", "dense") ?: "dense"

    fun loadParams(ctx: Context): FogParams {
        val sp = ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        val presetId = sp.getString("preset", "dense") ?: "dense"
        val base = FogParams.preset(if (presetId == "custom") "dense" else presetId)
        for (spec in FogParams.SPECS) {
            if (sp.contains("p_${spec.key}")) {
                base.set(spec.key, sp.getFloat("p_${spec.key}", base.get(spec.key)))
            }
        }
        return base
    }

    fun loadSplit(ctx: Context): Float =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getFloat("split", 0.5f).coerceIn(0.05f, 0.95f)

    fun saveFog(ctx: Context, preset: String, params: FogParams, split: Float) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE).edit().apply {
            putString("preset", preset)
            putFloat("split", split.coerceIn(0.05f, 0.95f))
            for (spec in FogParams.SPECS) {
                putFloat("p_${spec.key}", params.get(spec.key))
            }
            apply()
        }
    }

    fun loadDetector(ctx: Context): DetectorConfig {
        val sp = ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        return DetectorConfig(
            enabled = sp.getBoolean("det_enabled", true),
            dangerDistanceMeters = sp.getFloat("det_danger_m", 20f).coerceIn(8f, 45f),
            distanceCalibration = sp.getFloat("det_calib", 1.0f).coerceIn(0.6f, 1.6f),
            minConfidence = sp.getFloat("det_conf", 0.28f).coerceIn(0.15f, 0.65f),
            highAccuracyModel = sp.getBoolean("det_lite2", true),
            detectNonVehicles = sp.getBoolean("det_others", true),
            dehazeBeforeAi = sp.getBoolean("det_dehaze", true),
            showDistanceLabel = sp.getBoolean("det_dist_label", true),
            zoomScanEnabled = sp.getBoolean("det_zoom_scan", true)
        )
    }

    fun saveDetector(ctx: Context, c: DetectorConfig) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE).edit().apply {
            putBoolean("det_enabled", c.enabled)
            putFloat("det_danger_m", (c.dangerDistanceMeters * 2f).roundToInt() / 2f)
            putFloat("det_calib", c.distanceCalibration)
            putFloat("det_conf", c.minConfidence)
            putBoolean("det_lite2", c.highAccuracyModel)
            putBoolean("det_others", c.detectNonVehicles)
            putBoolean("det_dehaze", c.dehazeBeforeAi)
            putBoolean("det_dist_label", c.showDistanceLabel)
            putBoolean("det_zoom_scan", c.zoomScanEnabled)
            apply()
        }
    }
}
