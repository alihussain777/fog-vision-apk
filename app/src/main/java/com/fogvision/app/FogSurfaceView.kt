package com.fogvision.app

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLSurfaceView
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/**
 * Custom GLSurfaceView providing pinch-to-zoom (1x-6x), pan when zoomed,
 * draggable compare split line, and single-tap to toggle UI controls.
 */
class FogSurfaceView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs) {

    var fogRenderer: FogGLRenderer? = null
    var onSingleTap: (() -> Unit)? = null
    var onZoomChanged: ((Float) -> Unit)? = null
    var onSplitChanged: ((Float) -> Unit)? = null
    var onTransformChanged: ((zoom: Float, panX: Float, panY: Float) -> Unit)? = null

    var zoom = 1f
        private set
    var panX = 0f
        private set
    var panY = 0f
        private set

    private var downX = 0f
    private var downY = 0f
    private var lastX = 0f
    private var lastY = 0f
    private var draggingSplit = false
    private var movedFar = false
    private var scalingOccurred = false
    private var activePointerId = MotionEvent.INVALID_POINTER_ID

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val r = fogRenderer ?: return false
                val newZ = (zoom * detector.scaleFactor).coerceIn(1f, 6f)
                val targetZ = if (newZ < 1.03f) 1f else newZ
                val k = targetZ / zoom
                val cx = width * 0.5f
                val cy = height * 0.5f
                val fx = detector.focusX
                val fy = detector.focusY
                panX = fx - cx - (fx - cx - panX) * k
                panY = fy - cy - (fy - cy - panY) * k
                zoom = targetZ
                clampAndPush(r)
                scalingOccurred = true
                onZoomChanged?.invoke(zoom)
                return true
            }
        }
    )

    init {
        setEGLContextClientVersion(2)
        preserveEGLContextOnPause = true
    }

    fun resetZoom() {
        zoom = 1f
        panX = 0f
        panY = 0f
        fogRenderer?.let {
            it.zoom = 1f
            it.panX = 0f
            it.panY = 0f
        }
        onZoomChanged?.invoke(1f)
        onTransformChanged?.invoke(1f, 0f, 0f)
    }

    private fun clampAndPush(r: FogGLRenderer) {
        val (iw, ih) = r.currentImageSize()
        if (iw > 0 && ih > 0 && width > 0 && height > 0) {
            val scale = if (r.fillScreen) {
                maxOf(width.toFloat() / iw, height.toFloat() / ih)
            } else {
                minOf(width.toFloat() / iw, height.toFloat() / ih)
            }
            val mx = max(0f, (iw * scale * zoom - width) * 0.5f)
            val my = max(0f, (ih * scale * zoom - height) * 0.5f)
            panX = panX.coerceIn(-mx, mx)
            panY = panY.coerceIn(-my, my)
        } else {
            panX = 0f
            panY = 0f
        }
        r.zoom = zoom
        r.panX = panX
        r.panY = panY
        onTransformChanged?.invoke(zoom, panX, panY)
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        val r = fogRenderer ?: return true
        scaleDetector.onTouchEvent(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                activePointerId = event.getPointerId(0)
                downX = event.x
                downY = event.y
                lastX = event.x
                lastY = event.y
                movedFar = false
                scalingOccurred = false
                draggingSplit = false

                if (r.compare) {
                    val (iw, ih) = r.currentImageSize()
                    if (iw > 0 && ih > 0) {
                        val rect = FogGLRenderer.computeDisplayRect(
                            width.toFloat(), height.toFloat(),
                            iw.toFloat(), ih.toFloat(),
                            zoom, panX, panY,
                            r.fillScreen
                        )
                        val splitX = rect.left + r.split * rect.width()
                        if (abs(event.x - splitX) < 52f * resources.displayMetrics.density / 2f) {
                            draggingSplit = true
                        }
                    }
                }
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                draggingSplit = false
                movedFar = true
            }

            MotionEvent.ACTION_MOVE -> {
                if (scaleDetector.isInProgress) {
                    movedFar = true
                    return true
                }
                val idx = event.findPointerIndex(activePointerId)
                if (idx < 0) return true
                val x = event.getX(idx)
                val y = event.getY(idx)
                val dx = x - lastX
                val dy = y - lastY
                lastX = x
                lastY = y

                if (draggingSplit) {
                    movedFar = true
                    val (iw, ih) = r.currentImageSize()
                    if (iw > 0 && ih > 0) {
                        val rect = FogGLRenderer.computeDisplayRect(
                            width.toFloat(), height.toFloat(),
                            iw.toFloat(), ih.toFloat(),
                            zoom, panX, panY,
                            r.fillScreen
                        )
                        if (rect.width() > 1f) {
                            val newSplit = ((x - rect.left) / rect.width()).coerceIn(0.04f, 0.96f)
                            r.split = newSplit
                            onSplitChanged?.invoke(newSplit)
                        }
                    }
                    return true
                }

                if (hypot(x - downX, y - downY) > 12f) {
                    movedFar = true
                }
                if (movedFar && zoom > 1f) {
                    panX += dx
                    panY += dy
                    clampAndPush(r)
                }
            }

            MotionEvent.ACTION_POINTER_UP -> {
                val pIdx = event.actionIndex
                if (event.getPointerId(pIdx) == activePointerId) {
                    val newIdx = if (pIdx == 0) 1 else 0
                    if (newIdx < event.pointerCount) {
                        activePointerId = event.getPointerId(newIdx)
                        lastX = event.getX(newIdx)
                        lastY = event.getY(newIdx)
                    }
                }
            }

            MotionEvent.ACTION_UP -> {
                if (draggingSplit) {
                    onSplitChanged?.invoke(r.split)
                } else if (!movedFar && !scalingOccurred) {
                    onSingleTap?.invoke()
                }
                draggingSplit = false
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }

            MotionEvent.ACTION_CANCEL -> {
                draggingSplit = false
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }
        }
        return true
    }
}
