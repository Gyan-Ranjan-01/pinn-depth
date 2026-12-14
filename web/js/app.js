/**
 * Physics-Informed Relative Depth Estimation Web Application
 * Handles side-by-side synchronized view, point-to-point relative distance probing, and inference.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Elements
  const dualGrid = document.getElementById("dual-grid");
  const imgRgb = document.getElementById("img-rgb");
  const imgDepth = document.getElementById("img-depth");
  const boxRgb = document.getElementById("box-rgb");
  const boxDepth = document.getElementById("box-depth");
  const loadingOverlay = document.getElementById("loading-overlay");

  const modelSelect = document.getElementById("model-select");
  const colormapSelect = document.getElementById("colormap-select");
  const activeColormapLabel = document.getElementById("active-colormap-label");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const samplesContainer = document.getElementById("samples-container");

  const probeReadout = document.getElementById("probe-readout");
  const probeCoord = document.getElementById("probe-coord");
  const probeXyz = document.getElementById("probe-xyz");
  const probeVal = document.getElementById("probe-val");

  // 3D Hologram UI Controls
  const tabView3d = document.getElementById("tab-view-3d");
  const tabView2d = document.getElementById("tab-view-2d");
  const panelDepthSide = document.getElementById("panel-depth-side");
  const holoStyleWrap = document.getElementById("holo-style-wrap");
  const paletteWrap = document.getElementById("palette-wrap");
  const holoModeSelect = document.getElementById("holo-mode-select");
  const holoModeFs = document.getElementById("holo-mode-fs");
  const holoFsCoords = document.getElementById("holo-fs-coords");
  const rightPanelTitle = document.getElementById("right-panel-title");
  const boxHolo = document.getElementById("box-holo");
  const holoControlsCard = document.getElementById("holo-controls-card");
  const depthScaleBarCard = document.getElementById("depth-scale-bar-card");
  const hologramCanvas = document.getElementById("hologram-canvas");
  const btnSnapshot3d = document.getElementById("btn-snapshot-3d");
  const btnExportPly = document.getElementById("btn-export-ply");
  const btnExpand3d = document.getElementById("btn-expand-3d");
  const expand3dLabel = document.getElementById("expand-3d-label");
  const btnCursorRotate = document.getElementById("btn-cursor-rotate");
  const btnFilterSky = document.getElementById("btn-filter-sky");
  const btnAutoSpin = document.getElementById("btn-auto-spin");
  const btnResetCam = document.getElementById("btn-reset-cam");
  const sliderDepthMin = document.getElementById("slider-depth-min");
  const sliderDepthMax = document.getElementById("slider-depth-max");
  const sliderRelief = document.getElementById("slider-relief");
  const valDepthMin = document.getElementById("val-depth-min");
  const valDepthMax = document.getElementById("val-depth-max");
  const valRelief = document.getElementById("val-relief");
  const holoHudStatus = document.getElementById("holo-hud-status");
  const holoMeshStats = document.getElementById("holo-mesh-stats");
  const holoHudHint = document.getElementById("holo-hud-hint");

  const pinARgb = document.getElementById("pin-a-rgb");
  const pinBRgb = document.getElementById("pin-b-rgb");
  const pinADepth = document.getElementById("pin-a-depth");
  const pinBDepth = document.getElementById("pin-b-depth");
  const crosshairRgb = document.getElementById("crosshair-rgb");
  const crosshairDepth = document.getElementById("crosshair-depth");
  const btnPinMode = document.getElementById("btn-pin-mode");
  const btnResetPins = document.getElementById("btn-reset-pins");

  const compHeadline = document.getElementById("comp-headline");
  const compSummary = document.getElementById("comp-summary");
  const valPointA = document.getElementById("val-point-a");
  const valPointB = document.getElementById("val-point-b");
  const valDelta = document.getElementById("val-delta");
  const valConfidence = document.getElementById("val-confidence");

  const airlightSwatch = document.getElementById("airlight-swatch");
  const airlightVal = document.getElementById("airlight-val");
  const betaVal = document.getElementById("beta-val");
  const rangeVal = document.getElementById("range-val");
  const deviceBadge = document.getElementById("device-badge");

  // Depth Scale Bar & Color Legend Elements
  const depthScaleGradient = document.getElementById("depth-scale-gradient");
  const scalePointer = document.getElementById("scale-pointer");
  const pointerBubble = document.getElementById("pointer-bubble");
  const scaleRoleLeft = document.getElementById("scale-role-left");
  const scaleRoleRight = document.getElementById("scale-role-right");
  const scaleTick0 = document.getElementById("scale-tick-0");
  const scaleTick1 = document.getElementById("scale-tick-1");
  const probeMiniGradient = document.getElementById("probe-mini-gradient");
  const probeMiniPointer = document.getElementById("probe-mini-pointer");
  const miniLabelNear = document.getElementById("mini-label-near");
  const miniLabelFar = document.getElementById("mini-label-far");
  const sceneDimBadge = document.getElementById("scene-dim-badge");

  // Colormap Gradients for Interactive Scale Bar
  const COLORMAP_GRADIENTS = {
    thermal_ironbow: {
      normal: "linear-gradient(to right, #ffffff 0%, #feffa5 8%, #f59e0b 20%, #fb923c 38%, #e11d48 55%, #7c3aed 72%, #1e1b4b 88%, #020617 100%)",
      inverted: "linear-gradient(to right, #020617 0%, #1e1b4b 12%, #7c3aed 28%, #e11d48 45%, #fb923c 62%, #f59e0b 80%, #feffa5 92%, #ffffff 100%)",
    },
    thermal_rainbow: {
      normal: "linear-gradient(to right, #ffffff 0%, #ef4444 14%, #f97316 28%, #eab308 42%, #22c55e 58%, #06b6d4 72%, #2563eb 86%, #020617 100%)",
      inverted: "linear-gradient(to right, #020617 0%, #2563eb 14%, #06b6d4 28%, #22c55e 42%, #eab308 58%, #f97316 72%, #ef4444 86%, #ffffff 100%)",
    },
    distinct: {
      normal: "linear-gradient(to right, #ffff00 0%, #ff9900 15%, #f22e1f 30%, #d91a8c 45%, #7326d9 60%, #1f80f2 75%, #0d2e8c 90%, #000005 100%)",
      inverted: "linear-gradient(to right, #000005 0%, #0d2e8c 10%, #1f80f2 25%, #7326d9 40%, #d91a8c 55%, #f22e1f 70%, #ff9900 85%, #ffff00 100%)",
    },
    das_icvgip: {
      normal: "linear-gradient(to right, #ffff00 0%, #ff8c00 20%, #d91a40 45%, #2659e6 70%, #0f144d 85%, #000005 100%)",
      inverted: "linear-gradient(to right, #000005 0%, #0f144d 15%, #2659e6 30%, #d91a40 55%, #ff8c00 80%, #ffff00 100%)",
    },
    turbo: {
      normal: "linear-gradient(to right, #7a0403 0%, #d93806 18%, #f68925 36%, #b5de2b 54%, #35b779 68%, #31688e 82%, #440154 100%)",
      inverted: "linear-gradient(to right, #440154 0%, #31688e 18%, #35b779 32%, #b5de2b 46%, #f68925 64%, #d93806 82%, #7a0403 100%)",
    },
    inferno: {
      normal: "linear-gradient(to right, #fcffa4 0%, #f98e09 30%, #bc3754 55%, #57106e 80%, #000004 100%)",
      inverted: "linear-gradient(to right, #000004 0%, #57106e 20%, #bc3754 45%, #f98e09 70%, #fcffa4 100%)",
    },
    viridis: {
      normal: "linear-gradient(to right, #fde725 0%, #5ec962 30%, #21918c 55%, #3b528b 80%, #440154 100%)",
      inverted: "linear-gradient(to right, #440154 0%, #3b528b 20%, #21918c 45%, #5ec962 70%, #fde725 100%)",
    },
    magma: {
      normal: "linear-gradient(to right, #fcfdbf 0%, #fe9f6d 30%, #de4968 55%, #862781 80%, #000004 100%)",
      inverted: "linear-gradient(to right, #000004 0%, #862781 20%, #de4968 45%, #fe9f6d 70%, #fcfdbf 100%)",
    },
    grayscale: {
      normal: "linear-gradient(to right, #ffffff 0%, #000000 100%)",
      inverted: "linear-gradient(to right, #000000 0%, #ffffff 100%)",
    },
  };

  function updateDepthScaleBar() {
    const palKey = colormapSelect ? colormapSelect.value : "thermal_ironbow";
    const palData = COLORMAP_GRADIENTS[palKey] || COLORMAP_GRADIENTS.thermal_ironbow;
    const grad = palData.normal;

    if (depthScaleGradient) {
      depthScaleGradient.style.background = grad;
    }
    if (probeMiniGradient) {
      probeMiniGradient.style.background = grad;
    }

    if (scaleRoleLeft) {
      scaleRoleLeft.textContent = "CLOSE (Foreground)";
    }
    if (scaleRoleRight) {
      scaleRoleRight.textContent = "DISTANT (Sky / Far)";
    }
    if (scaleTick0) {
      scaleTick0.textContent = "0.00 (Near)";
    }
    if (scaleTick1) {
      scaleTick1.textContent = "1.00 (Far)";
    }
    if (miniLabelNear) {
      miniLabelNear.textContent = "Near";
    }
    if (miniLabelFar) {
      miniLabelFar.textContent = "Far";
    }
  }

  // Application State
  let currentSampleId = "garden";
  let currentFile = null;
  let currentData = null;
  let pinMode = true;
  let points = []; // [{x, y, relX, relY, depth}]
  let activeView = "3d"; // '3d' or '2d'
  let isExpanded3d = false;

  // Initialize WebGL 3D True-Color Hologram Engine
  const holoViewer =
    hologramCanvas && window.Hologram3DViewer
      ? new window.Hologram3DViewer(hologramCanvas, {
          onHover3D: (hit) => {
            handleProbeHover(hit.u, hit.v, true, false);
          },
          onClick3D: (hit) => {
            handlePointSelection(hit.u, hit.v);
          },
          onLeave3D: () => {
            handleProbeLeave(false);
          },
          onStatsChange: (st) => {
            if (holoMeshStats) {
              holoMeshStats.textContent =
                st.skyRemovedPct > 0
                  ? `${st.visiblePoints.toLocaleString()} pts • Sky hidden: ${st.skyRemovedPct}%`
                  : `${st.visiblePoints.toLocaleString()} pts • Background filled`;
            }
          },
        })
      : null;

  function setFullscreen3d(enable, syncNative = true) {
    isExpanded3d = Boolean(enable);
    if (isExpanded3d && activeView !== "3d") {
      setViewerMode("3d");
    }
    if (panelDepthSide) {
      panelDepthSide.classList.toggle("holo-fullscreen-active", isExpanded3d);
    }
    document.body.classList.toggle("holo-fs-lock", isExpanded3d);
    if (expand3dLabel) {
      expand3dLabel.textContent = isExpanded3d ? "Exit Full Screen" : "Full 3D";
    }
    if (holoModeFs && holoModeSelect) {
      holoModeFs.value = holoModeSelect.value;
    }

    if (syncNative && panelDepthSide) {
      const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
      if (isExpanded3d && !fsEl) {
        const req = panelDepthSide.requestFullscreen || panelDepthSide.webkitRequestFullscreen;
        if (req) {
          Promise.resolve(req.call(panelDepthSide)).catch(() => {});
        }
      } else if (!isExpanded3d && fsEl) {
        const exitFn = document.exitFullscreen || document.webkitExitFullscreen;
        if (exitFn) {
          Promise.resolve(exitFn.call(document)).catch(() => {});
        }
      }
    }
  }

  function setViewerMode(mode) {
    activeView = mode === "2d" ? "2d" : "3d";
    const is3d = activeView === "3d";

    if (tabView3d) tabView3d.classList.toggle("active", is3d);
    if (tabView2d) tabView2d.classList.toggle("active", !is3d);

    if (holoStyleWrap) holoStyleWrap.style.display = is3d ? "flex" : "none";
    if (paletteWrap) paletteWrap.style.display = is3d ? "none" : "flex";
    if (boxHolo) boxHolo.style.display = is3d ? "block" : "none";
    if (holoControlsCard) holoControlsCard.style.display = is3d ? "flex" : "none";
    if (boxDepth) boxDepth.style.display = is3d ? "none" : "block";
    if (depthScaleBarCard) depthScaleBarCard.style.display = is3d ? "none" : "block";
    if (btnSnapshot3d) btnSnapshot3d.style.display = is3d ? "inline-flex" : "none";
    if (btnExportPly) btnExportPly.style.display = is3d ? "inline-flex" : "none";
    if (btnExpand3d) btnExpand3d.style.display = is3d ? "inline-flex" : "none";

    if (!is3d && isExpanded3d) {
      setFullscreen3d(false, true);
    }

    if (rightPanelTitle) {
      rightPanelTitle.textContent = is3d ? "3D True-Color Hologram" : "Predicted Relative Depth";
    }
    if (activeColormapLabel) {
      if (is3d) {
        const opt = holoModeSelect ? holoModeSelect.options[holoModeSelect.selectedIndex] : null;
        activeColormapLabel.textContent = `${opt ? opt.text : "Original RGB"} • Cursor Rotate`;
      } else if (colormapSelect) {
        const selOpt = colormapSelect.options[colormapSelect.selectedIndex];
        activeColormapLabel.textContent = selOpt ? selOpt.text.split("(")[0].trim() : "Multi-Hue";
      }
    }

    if (holoViewer) {
      holoViewer.setVisible(is3d);
    }
  }

  // 1. Fetch Backend Health
  fetch("/health")
    .then((r) => r.json())
    .then((data) => {
      deviceBadge.textContent = `${data.device.toUpperCase()} • ${data.backbone.toUpperCase()}`;
    })
    .catch(() => {
      deviceBadge.textContent = "Offline";
    });

  // 2. Fetch Sample Gallery
  fetch("/api/samples")
    .then((r) => r.json())
    .then((samples) => {
      samplesContainer.innerHTML = "";
      samples.forEach((sample) => {
        const thumb = document.createElement("div");
        thumb.className = `sample-thumbnail ${sample.id === currentSampleId ? "active" : ""}`;
        thumb.title = sample.title;
        thumb.innerHTML = `<img src="${sample.url}" alt="${sample.title}">`;
        thumb.addEventListener("click", () => {
          document.querySelectorAll(".sample-thumbnail").forEach((el) => el.classList.remove("active"));
          thumb.classList.add("active");
          currentSampleId = sample.id;
          currentFile = null;
          resetPins();
          loadPrediction();
        });
        samplesContainer.appendChild(thumb);
      });
    });

  // 3. Load Prediction
  function loadPrediction(opts = {}) {
    const skipHoloReload = Boolean(opts.skipHoloReload);
    if (!skipHoloReload) {
      loadingOverlay.style.display = "flex";
    }
    const formData = new FormData();

    if (currentFile) {
      formData.append("file", currentFile);
    } else {
      formData.append("sample_id", currentSampleId);
    }

    formData.append("colormap", colormapSelect ? colormapSelect.value : "thermal_ironbow");
    formData.append("invert", "true");
    if (modelSelect) {
      formData.append("model_type", modelSelect.value);
    }
    // Optimal default parameters for clear thermal camera visualization
    formData.append("gamma", "1.35");
    formData.append("show_contours", "false");
    formData.append("use_clahe", "false");
    formData.append("msx_detail", "true");
    formData.append("msx_strength", "0.55");

    fetch("/api/predict", {
      method: "POST",
      body: formData,
    })
      .then((r) => {
        if (!r.ok) throw new Error("Inference failed");
        return r.json();
      })
      .then((data) => {
        currentData = data;
        imgRgb.src = data.original_image;
        imgDepth.src = data.depth_map_png;
        if (activeColormapLabel) {
          if (activeView === "3d") {
            const opt = holoModeSelect ? holoModeSelect.options[holoModeSelect.selectedIndex] : null;
            activeColormapLabel.textContent = `${opt ? opt.text : "Original RGB"} • Cursor Rotate`;
          } else {
            const selOpt = colormapSelect.options[colormapSelect.selectedIndex];
            activeColormapLabel.textContent = selOpt ? selOpt.text.split("(")[0].trim() : "Multi-Hue";
          }
        }

        if (holoHudStatus) {
          const skyPct = data.sky_coverage !== undefined ? data.sky_coverage : 0;
          holoHudStatus.textContent =
            holoViewer && holoViewer.filterSky
              ? `Sky Masked: ${skyPct}% • Original RGB Hologram`
              : `Full Scene Filled • Original RGB Hologram`;
        }

        if (!skipHoloReload && holoViewer && data.hologram_data_png) {
          holoViewer.loadSceneData(data.original_image, data.hologram_data_png);
        }

        // Update Physics Parameters Card
        const air = data.physics.airlight;
        const r = Math.round(air[0] * 255);
        const g = Math.round(air[1] * 255);
        const b = Math.round(air[2] * 255);
        airlightSwatch.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
        airlightVal.textContent = `[${air[0].toFixed(2)}, ${air[1].toFixed(2)}, ${air[2].toFixed(2)}]`;
        betaVal.textContent = data.physics.scattering_beta.toFixed(2);
        const dasBetaEl = document.getElementById("das-beta-val");
        if (dasBetaEl && data.physics.das_beta) {
          dasBetaEl.textContent = data.physics.das_beta.toFixed(2);
        }
        rangeVal.textContent = `[${data.statistics.min.toFixed(2)} – ${data.statistics.max.toFixed(2)}]`;

        if (sceneDimBadge && data.image_size) {
          sceneDimBadge.textContent = `${data.image_size[0]} × ${data.image_size[1]} px`;
        }
        updateDepthScaleBar();
      })
      .catch((err) => {
        console.error(err);
        alert("Error estimating depth: " + err.message);
      })
      .finally(() => {
        loadingOverlay.style.display = "none";
      });
  }

  // Initial setup & prediction load
  syncDepthRangeSliders("max");
  setViewerMode("3d");
  updateDepthScaleBar();
  loadPrediction();

  // 4. Hover Depth Probing & 3D Coordinate Synchronization
  function handleProbeHover(relX, relY, showCrosshairs = true, syncToHolo = true) {
    if (!currentData) return;

    const grid = currentData.probe_grid;
    const rows = grid.length;
    const cols = grid[0].length;
    const rIdx = Math.min(rows - 1, Math.floor(relY * rows));
    const cIdx = Math.min(cols - 1, Math.floor(relX * cols));
    let dVal = grid[rIdx][cIdx];
    let isSky = false;
    let xyzText = "-";

    if (holoViewer) {
      const q3 = holoViewer.queryCoordAtUV(relX, relY);
      if (q3) {
        dVal = q3.depth;
        isSky = q3.isSky;
        const [wx, wy, wz] = q3.worldPos;
        xyzText = `(${wx.toFixed(2)}, ${wy.toFixed(2)}, ${wz.toFixed(2)})`;
      }
      if (syncToHolo) {
        holoViewer.setExternalHover(relX, relY);
      }
    }

    const pixelX = Math.round(relX * currentData.image_size[0]);
    const pixelY = Math.round(relY * currentData.image_size[1]);

    probeCoord.textContent = `${pixelX}, ${pixelY}`;
    if (probeXyz) probeXyz.textContent = isSky ? "Sky (Infinity)" : xyzText;
    if (holoFsCoords) {
      holoFsCoords.textContent = isSky
        ? `Pixel (${pixelX}, ${pixelY}) • Sky Excluded`
        : `3D: ${xyzText} • d=${dVal.toFixed(2)}`;
    }
    probeVal.textContent = `${dVal.toFixed(2)} (${isSky ? "Sky Excluded" : dVal < 0.35 ? "Near" : dVal < 0.7 ? "Midground" : "Far"})`;

    if (showCrosshairs && crosshairRgb) {
      const xp = `${relX * 100}%`;
      const yp = `${relY * 100}%`;
      crosshairRgb.style.display = "block";
      crosshairRgb.style.left = xp;
      crosshairRgb.style.top = yp;

      if (crosshairDepth) {
        crosshairDepth.style.display = "block";
        crosshairDepth.style.left = xp;
        crosshairDepth.style.top = yp;
      }
    }

    // Update dynamic scale pointers
    const normP = Math.max(0, Math.min(100, dVal * 100));
    if (scalePointer && pointerBubble) {
      scalePointer.style.display = "block";
      scalePointer.style.left = `${normP}%`;
      pointerBubble.textContent = dVal.toFixed(2);
    }
    if (probeMiniPointer) {
      probeMiniPointer.style.display = "block";
      probeMiniPointer.style.left = `${normP}%`;
    }
  }

  function handleProbeLeave(syncToHolo = true) {
    if (crosshairRgb) crosshairRgb.style.display = "none";
    if (crosshairDepth) crosshairDepth.style.display = "none";
    if (scalePointer) scalePointer.style.display = "none";
    if (probeMiniPointer) probeMiniPointer.style.display = "none";
    if (syncToHolo && holoViewer) holoViewer.setExternalHover(null, null);
  }

  function handlePointSelection(relX, relY) {
    if (!currentData) return;

    const grid = currentData.probe_grid;
    const rows = grid.length;
    const cols = grid[0].length;
    const rIdx = Math.min(rows - 1, Math.floor(relY * rows));
    const cIdx = Math.min(cols - 1, Math.floor(relX * cols));
    const depth = grid[rIdx][cIdx];

    if (points.length >= 2) {
      resetPins();
    }

    points.push({
      relX,
      relY,
      xPercent: relX * 100,
      yPercent: relY * 100,
      depth,
    });

    renderPins();
    evaluateRelativeOrdering();
  }

  function attachBoxListeners(box) {
    if (!box) return;
    box.addEventListener("mousemove", (e) => {
      const rect = box.getBoundingClientRect();
      const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const relY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      handleProbeHover(relX, relY, true);
    });

    box.addEventListener("mouseleave", handleProbeLeave);

    box.addEventListener("click", (e) => {
      const rect = box.getBoundingClientRect();
      const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const relY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      handlePointSelection(relX, relY);
    });
  }

  attachBoxListeners(boxRgb);
  attachBoxListeners(boxDepth);

  function renderPins() {
    const allPinA = [pinARgb, pinADepth].filter(Boolean);
    const allPinB = [pinBRgb, pinBDepth].filter(Boolean);

    if (points.length >= 1) {
      allPinA.forEach((p) => {
        p.style.display = "flex";
        p.style.left = `${points[0].xPercent}%`;
        p.style.top = `${points[0].yPercent}%`;
      });
      valPointA.textContent = points[0].depth.toFixed(2);
    } else {
      allPinA.forEach((p) => (p.style.display = "none"));
      valPointA.textContent = "-";
    }

    if (points.length >= 2) {
      allPinB.forEach((p) => {
        p.style.display = "flex";
        p.style.left = `${points[1].xPercent}%`;
        p.style.top = `${points[1].yPercent}%`;
      });
      valPointB.textContent = points[1].depth.toFixed(2);
    } else {
      allPinB.forEach((p) => (p.style.display = "none"));
      valPointB.textContent = "-";
    }

    if (holoViewer) {
      holoViewer.setPins(
        points.map((pt, i) => ({
          relX: pt.relX,
          relY: pt.relY,
          color: i === 0 ? [0.15, 0.45, 1.0] : [0.95, 0.62, 0.08],
        }))
      );
    }
  }

  function resetPins() {
    points = [];
    renderPins();
    compHeadline.textContent = "Select Points A & B";
    compSummary.textContent = "Click anywhere on the image to place Point A, then click another object to place Point B.";
    valDelta.textContent = "-";
    valConfidence.textContent = "-";
  }

  btnResetPins.addEventListener("click", resetPins);

  function evaluateRelativeOrdering() {
    if (points.length < 2) {
      compHeadline.textContent = points.length === 1 ? "Point A Set — Click Point B" : "Select Points A & B";
      return;
    }

    const payload = {
      point_a: [points[0].relX, points[0].relY],
      point_b: [points[1].relX, points[1].relY],
      depth_grid: currentData.probe_grid,
    };

    fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then((r) => r.json())
      .then((res) => {
        compHeadline.textContent = res.closer;
        compSummary.textContent = res.summary;
        valDelta.textContent = res.delta.toFixed(3);
        valConfidence.textContent = `${res.confidence_score}%`;
      });
  }

  // 6. Model, View Switcher, 3D Hologram & Palette Controls
  if (tabView3d) tabView3d.addEventListener("click", () => setViewerMode("3d"));
  if (tabView2d) tabView2d.addEventListener("click", () => setViewerMode("2d"));

  if (btnExpand3d) {
    btnExpand3d.addEventListener("click", () => setFullscreen3d(!isExpanded3d, true));
  }

  document.addEventListener("fullscreenchange", () => {
    const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
    if (!fsEl && isExpanded3d) {
      setFullscreen3d(false, false);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && isExpanded3d) {
      setFullscreen3d(false, true);
    }
  });

  function applyHoloDisplayMode(modeVal) {
    if (holoModeSelect) holoModeSelect.value = modeVal;
    if (holoModeFs) holoModeFs.value = modeVal;
    if (holoViewer) holoViewer.setOptions({ displayMode: modeVal });
    if (activeView === "3d" && activeColormapLabel && holoModeSelect) {
      const opt = holoModeSelect.options[holoModeSelect.selectedIndex];
      activeColormapLabel.textContent = `${opt ? opt.text : "Original RGB"} • Cursor Rotate`;
    }
    if (holoHudHint) {
      holoHudHint.textContent =
        modeVal === "pyramid"
          ? "4-Side Pyramid Hologram active • Place acrylic pyramid at center • Drag to spin"
          : "Move cursor to rotate • Drag to orbit 360° • Scroll to zoom • Click object to probe (X, Y, Z)";
    }
  }

  if (holoModeSelect && holoViewer) {
    holoModeSelect.addEventListener("change", () => applyHoloDisplayMode(holoModeSelect.value));
  }
  if (holoModeFs && holoViewer) {
    holoModeFs.addEventListener("change", () => applyHoloDisplayMode(holoModeFs.value));
  }

  if (btnCursorRotate && holoViewer) {
    btnCursorRotate.addEventListener("click", () => {
      const next = !holoViewer.followCursor;
      holoViewer.setOptions({ followCursor: next });
      btnCursorRotate.classList.toggle("active", next);
      btnCursorRotate.textContent = next ? "Cursor Rotate: ON" : "Cursor Rotate: OFF";
    });
  }

  if (btnFilterSky && holoViewer) {
    btnFilterSky.addEventListener("click", () => {
      const next = !holoViewer.filterSky;
      holoViewer.setOptions({ filterSky: next });
      btnFilterSky.classList.toggle("active", next);
      btnFilterSky.textContent = next ? "Hide Sky: ON" : "Hide Sky: OFF";
      if (holoHudStatus && currentData) {
        const skyPct = currentData.sky_coverage !== undefined ? currentData.sky_coverage : 0;
        holoHudStatus.textContent = next
          ? `Sky Masked: ${skyPct}% • Original RGB Hologram`
          : `Full Scene Filled • Original RGB Hologram`;
      }
    });
  }

  if (btnAutoSpin && holoViewer) {
    btnAutoSpin.classList.toggle("active", holoViewer.autoSpin);
    btnAutoSpin.textContent = holoViewer.autoSpin ? "Auto-Spin: ON" : "Auto-Spin: OFF";
    btnAutoSpin.addEventListener("click", () => {
      const next = !holoViewer.autoSpin;
      holoViewer.setOptions({ autoSpin: next });
      btnAutoSpin.classList.toggle("active", next);
      btnAutoSpin.textContent = next ? "Auto-Spin: ON" : "Auto-Spin: OFF";
    });
  }

  if (btnResetCam && holoViewer) {
    btnResetCam.addEventListener("click", () => holoViewer.resetCamera());
  }

  if (btnSnapshot3d && holoViewer) {
    btnSnapshot3d.addEventListener("click", () => {
      const dataUrl = holoViewer.captureSnapshot();
      if (!dataUrl) return;
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = `${currentSampleId || "custom"}_3d_hologram.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    });
  }

  if (btnExportPly && holoViewer) {
    btnExportPly.addEventListener("click", () => {
      const blob = holoViewer.exportPLY();
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${currentSampleId || "custom"}_3d_mesh.ply`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  function syncDepthRangeSliders(changedSlider) {
    if (!sliderDepthMin || !sliderDepthMax) return;
    let mn = parseFloat(sliderDepthMin.value);
    let mx = parseFloat(sliderDepthMax.value);
    if (mn > mx - 0.08) {
      if (changedSlider === "min") mn = Math.max(0, mx - 0.08);
      else mx = Math.min(1, mn + 0.08);
      sliderDepthMin.value = mn.toFixed(2);
      sliderDepthMax.value = mx.toFixed(2);
    }
    if (valDepthMin) valDepthMin.textContent = mn.toFixed(2);
    if (valDepthMax) valDepthMax.textContent = mx.toFixed(2);
    if (holoViewer) holoViewer.setOptions({ depthMin: mn, depthMax: mx });
  }

  if (sliderDepthMin) sliderDepthMin.addEventListener("input", () => syncDepthRangeSliders("min"));
  if (sliderDepthMax) sliderDepthMax.addEventListener("input", () => syncDepthRangeSliders("max"));
  if (sliderRelief) {
    sliderRelief.addEventListener("input", () => {
      const r = parseFloat(sliderRelief.value);
      if (valRelief) valRelief.textContent = `${r.toFixed(2)}×`;
      if (holoViewer) holoViewer.setOptions({ reliefScale: r });
    });
  }

  if (modelSelect) modelSelect.addEventListener("change", loadPrediction);
  if (colormapSelect) {
    colormapSelect.addEventListener("change", () => {
      updateDepthScaleBar();
      loadPrediction({ skipHoloReload: true });
    });
  }

  // 8. File Upload
  dropzone.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      currentFile = e.target.files[0];
      currentSampleId = null;
      document.querySelectorAll(".sample-thumbnail").forEach((el) => el.classList.remove("active"));
      resetPins();
      loadPrediction();
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "var(--accent-blue)";
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.style.borderColor = "var(--border-medium)";
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "var(--border-medium)";
    if (e.dataTransfer.files.length > 0) {
      currentFile = e.dataTransfer.files[0];
      currentSampleId = null;
      document.querySelectorAll(".sample-thumbnail").forEach((el) => el.classList.remove("active"));
      resetPins();
      loadPrediction();
    }
  });

  // 9. Code Walkthrough Tabs & Copy Functionality
  const codeTabBtns = document.querySelectorAll(".code-tab-btn");
  const codeTabPanels = document.querySelectorAll(".code-tab-panel");

  codeTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-tab");
      codeTabBtns.forEach((b) => b.classList.remove("active"));
      codeTabPanels.forEach((p) => p.classList.remove("active"));

      btn.classList.add("active");
      const targetPanel = document.getElementById(targetId);
      if (targetPanel) {
        targetPanel.classList.add("active");
      }
    });
  });

  const copyCodeBtns = document.querySelectorAll(".copy-code-btn");
  copyCodeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetCodeId = btn.getAttribute("data-target");
      const codeElem = document.getElementById(targetCodeId);
      if (codeElem) {
        const textToCopy = codeElem.innerText || codeElem.textContent;
        navigator.clipboard.writeText(textToCopy).then(() => {
          const originalHtml = btn.innerHTML;
          btn.classList.add("copied");
          btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:4px;vertical-align:-1px;"><polyline points="20 6 9 17 4 12"/></svg>Copied`;
          setTimeout(() => {
            btn.classList.remove("copied");
            btn.innerHTML = originalHtml;
          }, 2000);
        }).catch((err) => {
          console.error("Failed to copy code:", err);
        });
      }
    });
  });
});

