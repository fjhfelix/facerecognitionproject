/**
 * AURA Biometric Vision Studio v3.0 - Interactive Frontend Engine
 * - 60fps Retina Canvas HUD with Smooth Spring Box Interpolation
 * - Adaptive Binary JPEG WebRTC Inference Loop + Server MJPEG Dual Mode
 * - Pure Web Audio API Biometric Harmonic Chimes
 * - Guided 5-Angle FaceID Scanner, Active eKYC Challenge, 1:N & 1:1 Image Studio
 * - Bilingual VI / EN Instant Switcher & Dark / Light Theme Persistence
 */

(() => {
  'use strict';

  // ================= BILINGUAL DICTIONARY =================
  const I18N = {
    vi: {
      nav_core: 'Trung tâm Thị giác',
      tab_live: 'Giám sát Trực tiếp',
      tab_challenge: 'Thử thách eKYC',
      tab_enroll: 'Đăng ký FaceID',
      tab_studio: 'Phòng Lab Ảnh AI',
      tab_dataset: 'Dữ liệu & Nhật ký',
      heading_live: 'Trung tâm Giám sát Sinh trắc học AI',
      subheading_live: 'Nhận diện đa khuôn mặt thời gian thực · Liveness 106 điểm mốc · Tư thế 3D & Giám sát tập trung',
      heading_challenge: 'Xác thực Thực thể sống Chủ động (Active eKYC)',
      subheading_challenge: 'Chống giả mạo ảnh in, màn hình điện thoại & video deepfake bằng thử thách sinh trắc 3 bước',
      heading_enroll: 'Đăng ký Danh tính Đa góc & Kho FaceID',
      subheading_enroll: 'Quét khuôn mặt 5 góc tự động hoặc tải ảnh hàng loạt — nạp nóng Vector 512 chiều ngay tức thì',
      heading_studio: 'Phòng Thí nghiệm Phân tích & Đối sánh Ảnh AI',
      subheading_studio: 'Nhận diện ảnh tập thể 1:N và xác minh sinh trắc học 1:1 độ chính xác cao',
      heading_dataset: 'Trí tuệ Dữ liệu (Dataset Intelligence) & Nhật ký Kiểm toán',
      subheading_dataset: 'Phân tích phân bố góc mặt 3D, lọc ảnh mờ/trùng lặp tự động và trích xuất báo cáo CSV',
      btn_sound: 'Âm thanh',
      btn_theme: 'Giao diện',
      kpi_perf: 'Hiệu năng AI',
      kpi_latency: 'Độ trễ suy luận:',
      kpi_recognitions: 'Tổng lượt nhận diện',
      kpi_today: 'Hôm nay:',
      kpi_vault: 'Kho Danh tính FaceID',
      kpi_vectors_lbl: 'vector 512 chiều',
      kpi_security: 'An ninh Anti-Spoofing',
      kpi_spoofs_sub: 'Cảnh báo giả mạo đã chặn',
      live_feed_title: 'Luồng Thị giác Trực tiếp',
      cam_ready_title: 'Hệ thống Thị giác AI Sẵn sàng',
      cam_ready_desc: 'Bật Camera để kích hoạt nhận diện khuôn mặt 512-D, kiểm tra thực thể sống 106 điểm mốc và la bàn tư thế 3D thời gian thực.',
      btn_enable_cam: 'Bật Camera Trực tiếp',
      btn_try_photo_lab: 'Hoặc thử với Ảnh Tĩnh',
      mode_integrated: '⚡ Tích hợp Toàn diện',
      mode_recog: '🎯 Chỉ Nhận diện',
      mode_pose: '🧭 Giám sát Tư thế 3D',
      telemetry_title: '🧬 Phân tích Sinh trắc Chủ thể',
      btn_quick_enroll: '+ Đăng ký mới',
      waiting_face: 'Đang chờ khuôn mặt...',
      lbl_attention: 'Độ tập trung',
      ear_waveform: 'Biểu đồ Chớp mắt (106-Pt EAR Waveform)',
      tuning_title: '🎛️ Tinh chỉnh AI Thời gian thực',
      lbl_sim_thresh: 'Ngưỡng Độ tin cậy (Cosine Similarity)',
      lbl_strictness: 'Chế độ Anti-Spoof',
      lbl_det_res: 'Độ phân giải Quét',
      recent_feed_title: '⚡ Nhật ký Nhận diện Gần nhất',
      btn_view_all: 'Xem tất cả →',
      no_events_yet: 'Chưa có bản ghi nhận diện nào.',
      kyc_scanner_title: '🛡️ Buồng Xác thực Thực thể sống (Active eKYC)',
      kyc_protocol_title: 'Quy trình Thử thách Sinh trắc 3 Bước',
      kyc_idle_title: 'Sẵn sàng Kiểm tra Chống Giả mạo',
      kyc_idle_desc: 'Hệ thống sẽ yêu cầu 3 hành động ngẫu nhiên (chớp mắt, xoay đầu 3D, biểu cảm) để chống ảnh in và video deepfake.',
      btn_start_kyc: 'Bắt đầu Thử thách eKYC',
      btn_reset: 'Đặt lại',
      enroll_cam_title: '📸 Quét Khuôn mặt Đa góc (Chuẩn FaceID)',
      btn_auto_scan: 'Quét Tự động',
      enroll_upload_title: '📁 Tải Ảnh Hàng loạt từ Máy tính',
      drop_photos_here: 'Kéo thả hoặc Chọn nhiều ảnh chân dung',
      drop_photos_sub: 'Hỗ trợ JPG, PNG, WEBP · Tự động cắt khuôn mặt 256×256, lọc ảnh mờ & trích xuất Vector CoreML ngay lập tức',
      vault_gallery_title: '🔐 Kho Danh tính Đã Đăng ký (Identity Vault)',
      studio_1n_title: '🔍 Phân tích Ảnh Đơn / Ảnh Nhóm (1:N Inspector)',
      btn_choose_photo: 'Chọn Ảnh Phân tích',
      inspect_drop_lbl: 'Tải lên bất kỳ bức ảnh cá nhân hoặc tập thể nào',
      studio_11_title: '⚖️ Đối sánh Sinh trắc 1:1 (Face Verification)',
      btn_compare_now: 'Đối sánh Ngay',
      ds_intel_title: '🧠 Phân tích Chất lượng Dataset & Phân bố Góc mặt 3D',
      ds_click_hint: 'Nhấn "Quét Chất lượng & Góc mặt" để kiểm tra độ đa dạng tư thế, phát hiện ảnh mờ/trùng lặp và ma trận tương đồng.',
      audit_logs_title: '📋 Nhật ký Kiểm toán Sinh trắc & Cảnh báo An ninh',
      btn_scan_ds: '🔍 Quét Chất lượng & Góc mặt',
      btn_clean_ds: '🧹 Tự động Dọn ảnh Mờ / Trùng lặp',
      ph_search_name: 'Tìm theo tên...',
      opt_all_liveness: 'Tất cả Liveness',
      btn_export_csv: '📥 Xuất CSV',
      btn_clear_logs: '🗑️ Xóa Log',
      th_photo: 'Ảnh',
      th_time: 'Thời gian',
      th_identity: 'Danh tính',
      th_match: 'Độ khớp',
      th_pose: 'Tư thế 3D',
      th_age_gen: 'Tuổi / GT',
      th_event: 'Sự kiện'
    },
    en: {
      nav_core: 'Vision Command',
      tab_live: 'Live Command',
      tab_challenge: 'Active eKYC',
      tab_enroll: 'FaceID Enroll',
      tab_studio: 'AI Photo Lab',
      tab_dataset: 'Dataset & Logs',
      heading_live: 'AI Biometric Vision Command Center',
      subheading_live: 'Real-time multi-face recognition · 106-landmark liveness · 3D pose & attention telemetry',
      heading_challenge: 'Active Biometric Liveness Verification (eKYC)',
      subheading_challenge: 'Defeat printed photos, phone replays & deepfakes with randomized 3-step live challenges',
      heading_enroll: 'Guided FaceID Enrollment & Identity Vault',
      subheading_enroll: '5-angle guided scan or drag-and-drop photo upload — instant 512-D hot-reload',
      heading_studio: 'AI Photo Inspector & 1:1 Verification Lab',
      subheading_studio: 'Deep 1:N group photo analysis and precision 1:1 biometric face verification',
      heading_dataset: 'Dataset Intelligence & Security Audit Logs',
      subheading_dataset: 'Analyze 3D pose diversity, auto-clean blurry/duplicate samples, and export CSV reports',
      btn_sound: 'Audio',
      btn_theme: 'Theme',
      kpi_perf: 'AI Throughput',
      kpi_latency: 'Inference latency:',
      kpi_recognitions: 'Total Recognitions',
      kpi_today: 'Today:',
      kpi_vault: 'Identity Vault',
      kpi_vectors_lbl: '512-D vectors',
      kpi_security: 'Anti-Spoof Shield',
      kpi_spoofs_sub: 'Spoof attempts blocked',
      live_feed_title: 'Live Biometric Stream',
      cam_ready_title: 'AI Vision Engine Ready',
      cam_ready_desc: 'Start camera to activate 512-D face recognition, 106-point liveness anti-spoofing, and real-time 3D pose telemetry.',
      btn_enable_cam: 'Start Live Camera',
      btn_try_photo_lab: 'Or Test in Photo Lab',
      mode_integrated: '⚡ Full Integrated',
      mode_recog: '🎯 Recognition Only',
      mode_pose: '🧭 3D Pose Monitor',
      telemetry_title: '🧬 Subject Biometric Telemetry',
      btn_quick_enroll: '+ Enroll New',
      waiting_face: 'Waiting for subject...',
      lbl_attention: 'Focus Score',
      ear_waveform: '106-Pt Eye Blink EAR Waveform',
      tuning_title: '🎛️ Real-Time AI Tuning',
      lbl_sim_thresh: 'Confidence Threshold (Cosine Sim)',
      lbl_strictness: 'Anti-Spoof Mode',
      lbl_det_res: 'Scan Resolution',
      recent_feed_title: '⚡ Recent Recognition Feed',
      btn_view_all: 'View All →',
      no_events_yet: 'No recognition events logged yet.',
      kyc_scanner_title: '🛡️ Active Liveness Chamber (eKYC)',
      kyc_protocol_title: '3-Step Biometric Verification Protocol',
      kyc_idle_title: 'Ready for Anti-Spoofing Check',
      kyc_idle_desc: 'Complete 3 randomized physical actions (blink, 3D head turn, smile) to verify live presence.',
      btn_start_kyc: 'Start eKYC Challenge',
      btn_reset: 'Reset',
      enroll_cam_title: '📸 Multi-Angle FaceID Scanner',
      btn_auto_scan: 'Auto Scan',
      enroll_upload_title: '📁 Batch Photo Upload',
      drop_photos_here: 'Drag & Drop or Select Portrait Photos',
      drop_photos_sub: 'JPG, PNG, WEBP · Auto 256×256 face crop, blur filter & instant CoreML vector indexing',
      vault_gallery_title: '🔐 Registered Identity Vault',
      studio_1n_title: '🔍 Single & Group Photo Inspector (1:N)',
      btn_choose_photo: 'Upload Photo',
      inspect_drop_lbl: 'Drop any portrait or group photo to inspect all faces',
      studio_11_title: '⚖️ 1:1 Biometric Face Verification',
      btn_compare_now: 'Verify Pair',
      ds_intel_title: '🧠 Dataset Quality & 3D Pose Distribution',
      ds_click_hint: 'Click "Scan Quality & Pose" to audit pose coverage, find blurry/duplicate images, and inspect centroid similarity.',
      audit_logs_title: '📋 Biometric Audit Trail & Security Alerts',
      btn_scan_ds: '🔍 Scan Quality & Pose',
      btn_clean_ds: '🧹 Auto-Clean Blurry / Duplicates',
      ph_search_name: 'Search by name...',
      opt_all_liveness: 'All Liveness',
      btn_export_csv: '📥 Export CSV',
      btn_clear_logs: '🗑️ Clear Logs',
      th_photo: 'Photo',
      th_time: 'Timestamp',
      th_identity: 'Identity',
      th_match: 'Match',
      th_pose: '3D Pose',
      th_age_gen: 'Age / Sex',
      th_event: 'Event'
    }
  };

  // ================= APPLICATION STATE =================
  const state = {
    lang: localStorage.getItem('aura_lang') || 'vi',
    theme: localStorage.getItem('aura_theme') || 'dark',
    soundEnabled: localStorage.getItem('aura_sound') !== '0',
    currentTab: document.body.dataset.initialTab || 'live',

    cameraActive: false,
    cameraSource: 'webrtc', // 'webrtc' | 'server'
    mirrored: true,
    mediaStream: null,
    hudStyle: 'cyber',
    activeMode: 'integrated',

    // Inference & Smooth 60fps HUD state
    inferBusy: false,
    detections: [],
    smoothBoxes: new Map(), // track_id -> [x1, y1, x2, y2]
    telemetry: { fps: 0, inference_ms: 0 },
    earSeries: new Array(48).fill(0.30),
    lastAnnouncedPerson: '',
    lastAnnouncedAt: 0,

    // Active eKYC Challenge tracking
    challenge: { active: false, status: 'IDLE', steps: [], current_index: 0 },
    prevChallengeIdx: 0,

    // Guided FaceID Enrollment state
    enrollScanning: false,
    enrollPlan: [
      { pose: 'Straight', labelVi: 'Nhìn thẳng', labelEn: 'Look Straight', target: 3, count: 0 },
      { pose: 'Left', labelVi: 'Quay sang trái', labelEn: 'Turn Left', target: 3, count: 0 },
      { pose: 'Right', labelVi: 'Quay sang phải', labelEn: 'Turn Right', target: 3, count: 0 },
      { pose: 'Up', labelVi: 'Ngẩng nhẹ lên', labelEn: 'Tilt Up', target: 3, count: 0 },
      { pose: 'Down', labelVi: 'Cúi nhẹ xuống', labelEn: 'Tilt Down', target: 3, count: 0 }
    ],
    enrollStepIdx: 0,
    lastEnrollShotAt: 0
  };

  // ================= WEB AUDIO BIOMETRIC SYNTHESIZER =================
  let audioCtx = null;
  function playChime(type = 'step') {
    if (!state.soundEnabled) return;
    try {
      if (!audioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return;
        audioCtx = new AC();
      }
      if (audioCtx.state === 'suspended') audioCtx.resume();
      const now = audioCtx.currentTime;

      const notes = {
        step: [[587.33, 0, 0.09], [880, 0.07, 0.14]],
        recognize: [[523.25, 0, 0.08], [659.25, 0.06, 0.12], [1046.5, 0.12, 0.20]],
        verified: [[523.25, 0, 0.09], [659.25, 0.08, 0.09], [783.99, 0.16, 0.10], [1046.5, 0.24, 0.28]],
        warn: [[311.13, 0, 0.12], [233.08, 0.11, 0.18]]
      }[type] || [[660, 0, 0.1]];

      notes.forEach(([freq, delay, dur]) => {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = type === 'warn' ? 'sawtooth' : 'sine';
        osc.frequency.setValueAtTime(freq, now + delay);
        gain.gain.setValueAtTime(0.001, now + delay);
        gain.gain.exponentialRampToValueAtTime(0.075, now + delay + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + delay + dur);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now + delay);
        osc.stop(now + delay + dur + 0.02);
      });
    } catch (_) {}
  }

  // ================= TOAST NOTIFICATIONS =================
  function showToast(msg, icon = '✨') {
    const stack = document.getElementById('toast-stack');
    if (!stack) return;
    const el = document.createElement('div');
    el.className = 'toast';
    el.innerHTML = `<span>${icon}</span><span>${msg}</span>`;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 0.25s';
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  // ================= THEME & LANGUAGE =================
  function applyTheme() {
    document.documentElement.setAttribute('data-theme', state.theme);
    const icon = document.getElementById('theme-icon');
    if (icon) icon.textContent = state.theme === 'dark' ? '🌙' : '☀️';
    localStorage.setItem('aura_theme', state.theme);
  }

  function applyLanguage() {
    const dict = I18N[state.lang] || I18N.vi;
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.getAttribute('data-i18n');
      if (dict[key]) el.textContent = dict[key];
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
      const key = el.getAttribute('data-i18n-placeholder');
      if (dict[key]) el.setAttribute('placeholder', dict[key]);
    });
    const lbl = document.getElementById('lang-label');
    if (lbl) lbl.textContent = state.lang.toUpperCase();
    updatePageHeadingForTab(state.currentTab);
    localStorage.setItem('aura_lang', state.lang);
    renderEnrollAnglePills();
  }

  function updatePageHeadingForTab(tab) {
    const dict = I18N[state.lang] || I18N.vi;
    const h = document.getElementById('page-heading');
    const sub = document.getElementById('page-subheading');
    const map = {
      live: ['heading_live', 'subheading_live'],
      challenge: ['heading_challenge', 'subheading_challenge'],
      enroll: ['heading_enroll', 'subheading_enroll'],
      studio: ['heading_studio', 'subheading_studio'],
      dataset: ['heading_dataset', 'subheading_dataset']
    }[tab] || ['heading_live', 'subheading_live'];
    if (h && dict[map[0]]) h.textContent = dict[map[0]];
    if (sub && dict[map[1]]) sub.textContent = dict[map[1]];
  }

  // ================= TAB NAVIGATION & SHARED CAMERA STAGE MOUNTING =================
  const liveVideo = document.getElementById('live-video');
  const serverMjpeg = document.getElementById('server-mjpeg');
  const hudCanvas = document.getElementById('live-hud-canvas');
  const camPlaceholder = document.getElementById('cam-placeholder');

  function mountCameraStageToTab(tab) {
    let targetStage = document.getElementById('live-stage');
    if (tab === 'challenge') targetStage = document.getElementById('kyc-stage-mount');
    else if (tab === 'enroll') targetStage = document.getElementById('enroll-stage-mount');

    if (targetStage && liveVideo.parentElement !== targetStage) {
      targetStage.appendChild(liveVideo);
      targetStage.appendChild(serverMjpeg);
      targetStage.appendChild(hudCanvas);
      targetStage.appendChild(camPlaceholder);
    }
  }

  window.switchTab = function switchTab(tab) {
    state.currentTab = tab;
    document.querySelectorAll('.nav-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.tab === tab);
    });
    document.querySelectorAll('.tab-pane').forEach((p) => {
      p.classList.toggle('active', p.id === `pane-${tab}`);
    });
    updatePageHeadingForTab(tab);
    mountCameraStageToTab(tab);

    if (tab === 'enroll') {
      loadIdentities();
      if (!state.cameraActive) startCamera();
    } else if (tab === 'challenge') {
      if (!state.cameraActive) startCamera();
    } else if (tab === 'dataset') {
      loadAuditLogs();
    }
  };

  document.querySelectorAll('.nav-btn').forEach((btn) => {
    btn.addEventListener('click', () => window.switchTab(btn.dataset.tab));
  });

  // ================= WEBRTC & SERVER CAMERA MANAGEMENT =================
  const offscreenCanvas = document.createElement('canvas');
  const offscreenCtx = offscreenCanvas.getContext('2d', { willReadFrequently: false });

  async function populateCameraDevices() {
    const sel = document.getElementById('webcam-device-select');
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !sel) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === 'videoinput');
      sel.innerHTML = '';
      cams.forEach((cam, idx) => {
        const opt = document.createElement('option');
        opt.value = cam.deviceId;
        opt.textContent = cam.label || `Camera ${idx + 1}`;
        sel.appendChild(opt);
      });
    } catch (_) {}
  }

  let startingCameraPromise = null;
  async function startCamera() {
    if (startingCameraPromise) return startingCameraPromise;
    startingCameraPromise = _startCameraImpl().finally(() => {
      startingCameraPromise = null;
    });
    return startingCameraPromise;
  }

  async function _startCameraImpl() {
    const toggleBtn = document.getElementById('btn-toggle-cam');

    if (state.cameraSource === 'server') {
      stopWebRTCStream();
      liveVideo.style.display = 'none';
      hudCanvas.style.display = 'none';
      serverMjpeg.style.display = 'block';
      serverMjpeg.src = `/video_feed?t=${Date.now()}`;
      camPlaceholder.classList.add('hidden');
      state.cameraActive = true;
      if (toggleBtn) {
        toggleBtn.textContent = '⏹ Stop Camera';
        toggleBtn.className = 'btn btn-sm btn-danger';
      }
      return;
    }

    // Browser WebRTC mode
    serverMjpeg.src = '';
    serverMjpeg.style.display = 'none';
    fetch('/api/camera/release', { method: 'POST' }).catch(() => {});

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast('Trình duyệt không cấp quyền WebRTC, tự động chuyển sang Server Camera', '⚠️');
      document.getElementById('camera-source-select').value = 'server';
      state.cameraSource = 'server';
      return startCamera();
    }

    try {
      stopWebRTCStream();
      const devId = document.getElementById('webcam-device-select')?.value;
      const constraints = {
        audio: false,
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30 },
          ...(devId ? { deviceId: { exact: devId } } : { facingMode: 'user' })
        }
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      state.mediaStream = stream;
      liveVideo.srcObject = stream;
      liveVideo.style.display = 'block';
      hudCanvas.style.display = 'block';
      await liveVideo.play();
      await populateCameraDevices();

      camPlaceholder.classList.add('hidden');
      state.cameraActive = true;
      if (toggleBtn) {
        toggleBtn.textContent = '⏹ Stop Camera';
        toggleBtn.className = 'btn btn-sm btn-danger';
      }
      pumpInferenceLoop();
    } catch (err) {
      showToast(`Không thể mở Camera trình duyệt (${err.message}). Bạn có thể thử Server Stream hoặc Phòng Lab Ảnh AI.`, '⚠️');
    }
  }

  function stopWebRTCStream() {
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    liveVideo.srcObject = null;
  }

  function stopCamera() {
    state.cameraActive = false;
    state.enrollScanning = false;
    stopWebRTCStream();
    serverMjpeg.src = '';
    serverMjpeg.style.display = 'none';
    fetch('/api/camera/release', { method: 'POST' }).catch(() => {});
    state.detections = [];
    camPlaceholder.classList.remove('hidden');

    const toggleBtn = document.getElementById('btn-toggle-cam');
    if (toggleBtn) {
      toggleBtn.textContent = '▶ Start Camera';
      toggleBtn.className = 'btn btn-sm btn-emerald';
    }
  }

  // ================= ADAPTIVE ZERO-BACKLOG INFERENCE PIPELINE =================
  async function pumpInferenceLoop() {
    if (!state.cameraActive || state.cameraSource !== 'webrtc') return;
    if (state.inferBusy || liveVideo.readyState < 2) {
      setTimeout(pumpInferenceLoop, 25);
      return;
    }

    state.inferBusy = true;
    const vw = liveVideo.videoWidth || 640;
    const vh = liveVideo.videoHeight || 480;
    const sendW = 480;
    const sendH = Math.round((vh / vw) * sendW);
    offscreenCanvas.width = sendW;
    offscreenCanvas.height = sendH;
    offscreenCtx.drawImage(liveVideo, 0, 0, sendW, sendH);

    offscreenCanvas.toBlob(
      async (blob) => {
        if (!blob || !state.cameraActive) {
          state.inferBusy = false;
          return;
        }
        try {
          const meshFlag = state.hudStyle === 'mesh' ? '1' : '0';
          const resp = await fetch(`/api/frame?mesh=${meshFlag}&mirrored=0`, {
            method: 'POST',
            headers: { 'Content-Type': 'image/jpeg' },
            body: blob
          });
          if (resp.ok) {
            const data = await resp.json();
            handleInferenceResult(data);
          }

          // If guided FaceID enrollment auto-scan is active, capture angle sample automatically!
          if (state.enrollScanning && state.currentTab === 'enroll') {
            await maybeAutoEnrollSample(blob);
          }
        } catch (_) {
        } finally {
          state.inferBusy = false;
          if (state.cameraActive && state.cameraSource === 'webrtc') {
            requestAnimationFrame(pumpInferenceLoop);
          }
        }
      },
      'image/jpeg',
      0.78
    );
  }

  function handleInferenceResult(data) {
    state.detections = data.detections || [];
    state.telemetry = data.telemetry || state.telemetry;

    // Update top KPIs
    document.getElementById('kpi-fps').textContent = (state.telemetry.fps || 0).toFixed(1);
    document.getElementById('kpi-ms').textContent = `${(state.telemetry.inference_ms || 0).toFixed(1)} ms`;
    if (state.telemetry.enrolled_identities !== undefined) {
      document.getElementById('kpi-identities').textContent = state.telemetry.enrolled_identities;
      document.getElementById('nav-id-count').textContent = state.telemetry.enrolled_identities;
      document.getElementById('kpi-vectors').textContent = state.telemetry.total_vectors || 0;
    }

    // Update Primary Subject Telemetry Panel
    const primary = state.detections[0];
    if (primary) {
      document.getElementById('subj-name').textContent = primary.is_known ? primary.name : (state.lang === 'vi' ? 'Chưa định danh (Unknown)' : 'Unknown Subject');
      const genderAge = primary.gender && primary.age ? `${primary.gender === 'M' ? 'Nam' : 'Nữ'} · ${primary.age}t` : '--';
      document.getElementById('subj-meta').textContent = `Cosine Sim: ${(primary.similarity * 100).toFixed(1)}% · ${genderAge} · Pose: ${primary.pose}`;

      const badge = document.getElementById('subj-liveness-badge');
      badge.textContent = `${primary.liveness} ${Math.round(primary.liveness_score * 100)}%`;
      badge.className = 'status-pill ' + (primary.liveness === 'LIVE' ? 'status-live' : primary.liveness === 'FAKE' ? 'status-fake' : 'status-warn');

      document.getElementById('subj-yaw').textContent = `${primary.user_yaw > 0 ? '+' : ''}${primary.user_yaw}°`;
      document.getElementById('subj-pitch').textContent = `${primary.pitch > 0 ? '+' : ''}${primary.pitch}°`;
      const attEl = document.getElementById('subj-attention');
      attEl.textContent = `${Math.round(primary.attention_score)}%`;
      attEl.style.color = primary.distraction_alert ? 'var(--accent-rose)' : 'var(--accent-emerald)';

      document.getElementById('subj-ear').textContent = primary.ear.toFixed(2);
      document.getElementById('subj-blinks').textContent = primary.blink_count;

      state.earSeries.push(primary.ear);
      if (state.earSeries.length > 48) state.earSeries.shift();
      drawEarSparkline();

      const sigWrap = document.getElementById('subj-signals');
      sigWrap.innerHTML = (primary.liveness_reasons || [])
        .map((r) => `<span class="signal-tag">${r}</span>`)
        .join('');

      // Audio chime when recognizing a known person cleanly
      const now = Date.now();
      if (primary.is_known && primary.liveness === 'LIVE') {
        if (primary.name !== state.lastAnnouncedPerson || now - state.lastAnnouncedAt > 12000) {
          state.lastAnnouncedPerson = primary.name;
          state.lastAnnouncedAt = now;
          playChime('recognize');
        }
      }
    } else {
      document.getElementById('subj-name').textContent = I18N[state.lang].waiting_face;
      document.getElementById('subj-liveness-badge').textContent = 'IDLE';
    }

    // Update Active eKYC Challenge UI if present
    if (data.challenge) {
      updateChallengeUI(data.challenge);
    }
  }

  // ================= 60FPS RETINA VECTOR HUD CANVAS RENDERER =================
  function renderHudLoop() {
    requestAnimationFrame(renderHudLoop);
    if (!state.cameraActive || state.cameraSource !== 'webrtc') return;

    const rect = hudCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (cw <= 0 || ch <= 0) return;

    if (hudCanvas.width !== cw || hudCanvas.height !== ch) {
      hudCanvas.width = cw;
      hudCanvas.height = ch;
    }

    const ctx = hudCanvas.getContext('2d');
    ctx.save();
    ctx.clearRect(0, 0, cw, ch);
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    const activeIds = new Set();

    state.detections.forEach((det) => {
      activeIds.add(det.track_id);
      let [nx1, ny1, nx2, ny2] = det.bbox_norm;
      if (state.mirrored) {
        const tmp1 = 1.0 - nx2;
        const tmp2 = 1.0 - nx1;
        nx1 = tmp1;
        nx2 = tmp2;
      }

      const target = [nx1 * W, ny1 * H, nx2 * W, ny2 * H];
      const prev = state.smoothBoxes.get(det.track_id) || target;
      const alpha = 0.38;
      const box = prev.map((v, i) => v + (target[i] - v) * alpha);
      state.smoothBoxes.set(det.track_id, box);

      const [x1, y1, x2, y2] = box;
      const bw = x2 - x1;
      const bh = y2 - y1;

      let accent = '#f43f5e'; // Unknown coral
      if (det.liveness === 'FAKE') accent = '#f59e0b';
      else if (det.liveness === 'VERIFYING') accent = '#38bdf8';
      else if (det.is_known) accent = '#10b981';

      // 1. Optional 106-Landmark Cyan Biometric Mesh
      if (state.hudStyle === 'mesh' && det.landmarks_106_norm) {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.85)';
        det.landmarks_106_norm.forEach(([lx, ly]) => {
          const px = (state.mirrored ? 1.0 - lx : lx) * W;
          const py = ly * H;
          ctx.beginPath();
          ctx.arc(px, py, 1.4, 0, Math.PI * 2);
          ctx.fill();
        });
      } else if (state.hudStyle !== 'minimal' && det.kps5_norm) {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.9)';
        det.kps5_norm.forEach(([kx, ky]) => {
          const px = (state.mirrored ? 1.0 - kx : kx) * W;
          const py = ky * H;
          ctx.beginPath();
          ctx.arc(px, py, 2.4, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      // 2. Corner-Bracket Cyber Target Reticle
      const arm = Math.max(16, Math.min(bw, bh) * 0.21);
      ctx.strokeStyle = accent;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1;
      ctx.strokeRect(x1, y1, bw, bh);

      ctx.globalAlpha = 1.0;
      ctx.lineWidth = 2.6;
      ctx.shadowColor = accent;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      // TL
      ctx.moveTo(x1, y1 + arm); ctx.lineTo(x1, y1); ctx.lineTo(x1 + arm, y1);
      // TR
      ctx.moveTo(x2 - arm, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + arm);
      // BL
      ctx.moveTo(x1, y2 - arm); ctx.lineTo(x1, y2); ctx.lineTo(x1 + arm, y2);
      // BR
      ctx.moveTo(x2 - arm, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - arm);
      ctx.stroke();
      ctx.shadowBlur = 0;

      // 3. 3D Gaze / Pose Vector from Nose
      if (state.hudStyle !== 'minimal') {
        let noseX = (x1 + x2) / 2;
        let noseY = (y1 + y2) / 2;
        if (det.kps5_norm && det.kps5_norm[2]) {
          noseX = (state.mirrored ? 1.0 - det.kps5_norm[2][0] : det.kps5_norm[2][0]) * W;
          noseY = det.kps5_norm[2][1] * H;
        }
        const vecLen = Math.min(55, bw * 0.34);
        const yawRad = (det.user_yaw * Math.PI) / 180;
        const pitchRad = (det.pitch * Math.PI) / 180;
        const endX = noseX + Math.sin(yawRad) * vecLen;
        const endY = noseY - Math.sin(pitchRad) * vecLen;

        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(noseX, noseY);
        ctx.lineTo(endX, endY);
        ctx.stroke();
        ctx.fillStyle = '#38bdf8';
        ctx.beginPath();
        ctx.arc(endX, endY, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // 4. Floating Glassmorphic Identity Tag
      const simPct = Math.round(det.similarity * 100);
      const title = det.is_known ? `${det.name} · ${simPct}%` : `UNKNOWN · ${simPct}%`;
      const attrTxt = det.gender && det.age ? ` · ${det.gender}${det.age}` : '';
      const sub = `${det.liveness} ${Math.round(det.liveness_score * 100)}% · ${det.pose}${attrTxt}`;

      ctx.font = '700 13px "Plus Jakarta Sans", sans-serif';
      const tw1 = ctx.measureText(title).width;
      ctx.font = '600 11px "JetBrains Mono", monospace';
      const tw2 = ctx.measureText(sub).width;

      const cardW = Math.max(tw1, tw2, 148) + 22;
      const cardH = 46;
      const cx = Math.max(6, Math.min(x1, W - cardW - 6));
      const cy = y1 > cardH + 10 ? y1 - cardH - 8 : y2 + 8;

      ctx.fillStyle = 'rgba(10, 15, 28, 0.82)';
      ctx.beginPath();
      ctx.roundRect(cx, cy, cardW, cardH, 9);
      ctx.fill();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = accent;
      ctx.font = '700 13px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(title, cx + 10, cy + 18);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 10.8px "JetBrains Mono", monospace';
      ctx.fillText(sub, cx + 10, cy + 34);

      // Confidence micro-bar
      const barMax = cardW - 20;
      ctx.fillStyle = 'rgba(255,255,255,0.12)';
      ctx.fillRect(cx + 10, cy + cardH - 5, barMax, 2.5);
      ctx.fillStyle = accent;
      ctx.fillRect(cx + 10, cy + cardH - 5, barMax * Math.min(1, Math.max(0.06, det.similarity)), 2.5);
    });

    // Cleanup stale smoothed boxes
    for (const k of state.smoothBoxes.keys()) {
      if (!activeIds.has(k)) state.smoothBoxes.delete(k);
    }

    // 5. FaceID Circular Progress Ring Overlay on Challenge or Enroll tabs
    if (state.currentTab === 'challenge' || (state.currentTab === 'enroll' && state.enrollScanning)) {
      const r = Math.min(W, H) * 0.37;
      const cx = W / 2;
      const cy = H / 2;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();

      let prog = 0;
      if (state.currentTab === 'challenge' && state.challenge.total_steps > 0) {
        prog = state.challenge.status === 'PASSED' ? 1 : state.challenge.current_index / state.challenge.total_steps;
      } else if (state.currentTab === 'enroll') {
        const tot = state.enrollPlan.reduce((s, p) => s + p.target, 0);
        const cur = state.enrollPlan.reduce((s, p) => s + p.count, 0);
        prog = cur / Math.max(1, tot);
      }

      if (prog > 0) {
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 5;
        ctx.shadowColor = '#10b981';
        ctx.shadowBlur = 14;
        ctx.beginPath();
        ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * prog);
        ctx.stroke();
        ctx.shadowBlur = 0;
      }
    }

    ctx.restore();
  }

  function drawEarSparkline() {
    const cvs = document.getElementById('ear-sparkline');
    if (!cvs) return;
    const ctx = cvs.getContext('2d');
    const w = cvs.width;
    const h = cvs.height;
    ctx.clearRect(0, 0, w, h);

    // Blink threshold guide line (~0.20)
    const mapY = (val) => h - Math.max(0, Math.min(1, (val - 0.10) / 0.32)) * (h - 8) - 4;
    ctx.strokeStyle = 'rgba(244, 63, 94, 0.35)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, mapY(0.20));
    ctx.lineTo(w, mapY(0.20));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    state.earSeries.forEach((v, idx) => {
      const x = (idx / (state.earSeries.length - 1)) * w;
      const y = mapY(v);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // ================= ACTIVE eKYC CHALLENGE CONTROLLER =================
  function updateChallengeUI(ch) {
    const prevStatus = state.challenge.status;
    state.challenge = ch;

    document.getElementById('kyc-timer-badge').textContent = ch.active ? `${ch.remaining_sec.toFixed(1)}s` : ch.status;

    const iconEl = document.getElementById('kyc-current-icon');
    const titleEl = document.getElementById('kyc-current-title');
    const subEl = document.getElementById('kyc-current-sub');
    const listEl = document.getElementById('kyc-steps-list');

    if (ch.status === 'RUNNING' && ch.current_step) {
      if (ch.current_index > state.prevChallengeIdx) {
        playChime('step');
        state.prevChallengeIdx = ch.current_index;
      }
      iconEl.textContent = ch.current_step.icon;
      titleEl.textContent = state.lang === 'vi' ? ch.current_step.vi : ch.current_step.en;
      subEl.textContent = `Bước ${ch.current_index + 1} / ${ch.total_steps} — Thực hiện trước Camera`;
    } else if (ch.status === 'PASSED') {
      if (prevStatus === 'RUNNING') {
        playChime('verified');
        showToast('Xác thực Thực thể sống eKYC Thành công!', '🛡️');
        refreshDashboardAnalytics();
      }
      iconEl.textContent = '✅';
      titleEl.textContent = state.lang === 'vi' ? 'XÁC THỰC SINH TRẮC THÀNH CÔNG!' : 'BIOMETRIC LIVENESS VERIFIED!';
      subEl.textContent = `Subject: ${ch.verified_identity || 'Live Human'} · Time: ${ch.completed_at || 'Now'}`;
    } else if (ch.status === 'FAILED') {
      if (prevStatus === 'RUNNING') playChime('warn');
      iconEl.textContent = '⏱️';
      titleEl.textContent = state.lang === 'vi' ? 'Hết thời gian thử thách' : 'Challenge Timed Out';
      subEl.textContent = state.lang === 'vi' ? 'Nhấn Bắt đầu để thử lại.' : 'Click Start to try again.';
    } else if (ch.status === 'IDLE') {
      const dict = I18N[state.lang] || I18N.vi;
      iconEl.textContent = '🛡️';
      titleEl.textContent = dict.kyc_idle_title;
      subEl.textContent = dict.kyc_idle_desc;
    }

    if (listEl && ch.steps) {
      listEl.innerHTML = ch.steps
        .map((st, idx) => {
          const isDone = ch.status === 'PASSED' || idx < ch.current_index;
          const isCurr = ch.status === 'RUNNING' && idx === ch.current_index;
          const cls = isDone ? 'done' : isCurr ? 'current' : '';
          const mark = isDone ? '✅' : st.icon;
          const txt = state.lang === 'vi' ? st.vi : st.en;
          return `<div class="challenge-step-row ${cls}"><span>${mark}</span><span>${idx + 1}. ${txt}</span></div>`;
        })
        .join('');
    }
  }

  document.getElementById('btn-start-challenge')?.addEventListener('click', async () => {
    if (!state.cameraActive) await startCamera();
    state.prevChallengeIdx = 0;
    const res = await fetch('/api/challenge/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ steps: 3 })
    });
    const data = await res.json();
    if (data.challenge) updateChallengeUI(data.challenge);
  });

  document.getElementById('btn-stop-challenge')?.addEventListener('click', async () => {
    const res = await fetch('/api/challenge/stop', { method: 'POST' });
    const data = await res.json();
    if (data.challenge) updateChallengeUI(data.challenge);
  });

  // ================= GUIDED FACEID ENROLLMENT & VAULT =================
  function renderEnrollAnglePills() {
    const wrap = document.getElementById('enroll-angle-pills');
    if (!wrap) return;
    wrap.innerHTML = state.enrollPlan
      .map((step, idx) => {
        const isDone = step.count >= step.target;
        const isActive = state.enrollScanning && idx === state.enrollStepIdx;
        const cls = isDone ? 'done' : isActive ? 'active' : '';
        const lbl = state.lang === 'vi' ? step.labelVi : step.labelEn;
        return `<div class="angle-pill ${cls}">${lbl}<br/><span class="mono">${step.count}/${step.target}</span></div>`;
      })
      .join('');

    const total = state.enrollPlan.reduce((s, p) => s + p.target, 0);
    const done = state.enrollPlan.reduce((s, p) => s + p.count, 0);
    const badge = document.getElementById('enroll-counter-badge');
    if (badge) badge.textContent = `${done} / ${total}`;
  }

  async function maybeAutoEnrollSample(blob) {
    const now = Date.now();
    if (now - state.lastEnrollShotAt < 380) return;

    const name = document.getElementById('enroll-person-name')?.value.trim();
    if (!name) {
      state.enrollScanning = false;
      return;
    }

    const currentPlan = state.enrollPlan[state.enrollStepIdx];
    if (!currentPlan) {
      state.enrollScanning = false;
      return;
    }

    state.lastEnrollShotAt = now;
    const fd = new FormData();
    fd.append('name', name);
    fd.append('target_pose', currentPlan.pose);
    fd.append('frame', blob, 'enroll.jpg');

    const res = await fetch('/api/enroll/frame', { method: 'POST', body: fd });
    const data = await res.json();
    const hint = document.getElementById('enroll-live-hint');

    if (data.ok) {
      currentPlan.count += 1;
      playChime('step');
      if (data.thumbnail) {
        const strip = document.getElementById('enroll-thumb-strip');
        const img = document.createElement('img');
        img.src = data.thumbnail;
        strip.prepend(img);
      }

      if (currentPlan.count >= currentPlan.target) {
        state.enrollStepIdx += 1;
      }
      renderEnrollAnglePills();

      if (state.enrollStepIdx >= state.enrollPlan.length) {
        state.enrollScanning = false;
        playChime('verified');
        if (hint) hint.textContent = `🎉 Hoàn tất đăng ký FaceID cho ${name}! Đã nạp nóng ${data.total_vectors} vector 512-D.`;
        document.getElementById('btn-start-guided-enroll').innerHTML = '<span>✨</span> <span>Quét Tự động</span>';
        showToast(`Đăng ký thành công ${name} vào Kho Danh tính!`, '🎉');
        loadIdentities();
      } else {
        const nxt = state.enrollPlan[state.enrollStepIdx];
        if (hint) hint.textContent = `👉 Góc tiếp theo: ${state.lang === 'vi' ? nxt.labelVi : nxt.labelEn} (${nxt.count}/${nxt.target})`;
      }
    } else if (hint) {
      const targetTxt = state.lang === 'vi' ? currentPlan.labelVi : currentPlan.labelEn;
      hint.textContent = `⏳ Đang chờ tư thế "${targetTxt}" — ${data.reason || ''}`;
    }
  }

  document.getElementById('btn-start-guided-enroll')?.addEventListener('click', async () => {
    const name = document.getElementById('enroll-person-name')?.value.trim();
    if (!name) {
      showToast('Vui lòng nhập tên danh tính trước khi quét!', '⚠️');
      document.getElementById('enroll-person-name')?.focus();
      return;
    }
    if (!state.cameraActive) await startCamera();

    if (state.enrollScanning) {
      state.enrollScanning = false;
      document.getElementById('btn-start-guided-enroll').innerHTML = '<span>✨</span> <span>Quét Tự động</span>';
      return;
    }

    state.enrollPlan.forEach((p) => { p.count = 0; });
    state.enrollStepIdx = 0;
    state.enrollScanning = true;
    document.getElementById('enroll-thumb-strip').innerHTML = '';
    renderEnrollAnglePills();
    document.getElementById('btn-start-guided-enroll').innerHTML = '<span>⏹</span> <span>Dừng Quét</span>';
    document.getElementById('enroll-live-hint').textContent = '👉 Bước 1: Hãy nhìn thẳng vào Camera...';
  });

  document.getElementById('btn-single-capture')?.addEventListener('click', async () => {
    const name = document.getElementById('enroll-person-name')?.value.trim();
    if (!name) {
      showToast('Vui lòng nhập tên danh tính!', '⚠️');
      return;
    }
    if (!state.cameraActive || liveVideo.readyState < 2) {
      await startCamera();
      return;
    }
    offscreenCanvas.width = liveVideo.videoWidth || 640;
    offscreenCanvas.height = liveVideo.videoHeight || 480;
    offscreenCtx.drawImage(liveVideo, 0, 0);
    offscreenCanvas.toBlob(async (blob) => {
      const fd = new FormData();
      fd.append('name', name);
      fd.append('target_pose', 'Any');
      fd.append('frame', blob, 'shot.jpg');
      const res = await fetch('/api/enroll/frame', { method: 'POST', body: fd });
      const data = await res.json();
      if (data.ok) {
        playChime('step');
        showToast(`Đã lưu & huấn luyện tức thì 1 mẫu góc ${data.pose} cho ${name}!`, '📸');
        if (data.thumbnail) {
          const img = document.createElement('img');
          img.src = data.thumbnail;
          document.getElementById('enroll-thumb-strip').prepend(img);
        }
        loadIdentities();
      } else {
        showToast(data.reason || 'Không thể chụp mẫu', '⚠️');
      }
    }, 'image/jpeg', 0.9);
  });

  // Batch Photo Upload Enrollment
  const enrollFilesInput = document.getElementById('enroll-files-input');
  async function handleBatchEnrollFiles(files) {
    const name = document.getElementById('upload-person-name')?.value.trim() || document.getElementById('enroll-person-name')?.value.trim();
    if (!name) {
      showToast('Vui lòng nhập tên danh tính trước khi tải ảnh lên!', '⚠️');
      document.getElementById('upload-person-name')?.focus();
      return;
    }
    if (!files || files.length === 0) return;

    const statusBox = document.getElementById('upload-enroll-result');
    statusBox.textContent = `⏳ Đang xử lý & trích xuất Vector 512-D cho ${files.length} ảnh...`;

    const fd = new FormData();
    fd.append('name', name);
    Array.from(files).forEach((f) => fd.append('photos', f));

    const res = await fetch('/api/enroll/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.ok) {
      playChime('verified');
      statusBox.innerHTML = `<span style="color:var(--accent-emerald);font-weight:700;">✅ Đã nạp thành công ${data.enrolled_count} khuôn mặt cho "${data.person}"!</span>` +
        (data.rejected_count > 0 ? ` (Đã lọc bỏ ${data.rejected_count} ảnh không đạt chuẩn)` : '');
      const strip = document.getElementById('upload-thumb-strip');
      strip.innerHTML = (data.thumbnails || []).map((t) => `<img src="${t}" />`).join('');
      loadIdentities();
    } else {
      statusBox.innerHTML = `<span style="color:var(--accent-rose);">❌ ${data.error || 'Không tìm thấy khuôn mặt hợp lệ trong ảnh tải lên.'}</span>`;
    }
  }

  enrollFilesInput?.addEventListener('change', (e) => handleBatchEnrollFiles(e.target.files));

  const enrollDrop = document.getElementById('enroll-dropzone');
  if (enrollDrop) {
    ['dragover', 'dragenter'].forEach((ev) => enrollDrop.addEventListener(ev, (e) => { e.preventDefault(); enrollDrop.classList.add('dragover'); }));
    ['dragleave', 'drop'].forEach((ev) => enrollDrop.addEventListener(ev, (e) => { e.preventDefault(); enrollDrop.classList.remove('dragover'); }));
    enrollDrop.addEventListener('drop', (e) => handleBatchEnrollFiles(e.dataTransfer.files));
  }

  async function loadIdentities() {
    try {
      const res = await fetch('/api/identities');
      const data = await res.json();
      document.getElementById('kpi-identities').textContent = data.total_identities || 0;
      document.getElementById('nav-id-count').textContent = data.total_identities || 0;
      document.getElementById('kpi-vectors').textContent = data.total_vectors || 0;

      const grid = document.getElementById('vault-gallery-grid');
      if (!grid) return;

      if (!data.identities || data.identities.length === 0) {
        grid.innerHTML = `<div style="grid-column:1/-1;text-align:center;color:var(--text-muted);padding:24px;">Chưa có danh tính nào trong kho. Hãy dùng bộ Quét FaceID hoặc Tải ảnh ở trên để đăng ký ngay!</div>`;
        return;
      }

      grid.innerHTML = data.identities
        .map((person) => {
          const avatar = person.avatar || 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="%231e293b"/><text x="50%" y="54%" fill="%2394a3b8" font-size="24" text-anchor="middle" dominant-baseline="middle">👤</text></svg>';
          return `
            <div class="identity-card">
              <div class="id-card-top">
                <img class="id-avatar" src="${avatar}" alt="${person.name}" />
                <div style="min-width:0;flex:1;">
                  <div style="font-weight:800;font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${person.name}</div>
                  <div class="mono" style="font-size:11.5px;color:var(--text-secondary);">${person.image_count} ảnh · ${person.embedding_count} vectors</div>
                  <span class="status-pill ${person.is_trained ? 'status-live' : 'status-warn'}" style="margin-top:4px;font-size:10px;padding:2px 8px;">
                    ${person.is_trained ? '512-D ACTIVE' : 'UNINDEXED'}
                  </span>
                </div>
              </div>
              <div style="display:flex;gap:6px;">
                <button class="btn btn-sm btn-ghost" style="flex:1;" onclick="window.renameIdentityPrompt('${person.name}')">✏️ Đổi tên</button>
                <button class="btn btn-sm btn-danger" onclick="window.deleteIdentityPrompt('${person.name}')">🗑️</button>
              </div>
            </div>
          `;
        })
        .join('');
    } catch (_) {}
  }

  window.deleteIdentityPrompt = async function (name) {
    if (!confirm(`Xóa danh tính "${name}" và toàn bộ vector sinh trắc?`)) return;
    await fetch(`/api/identities/${encodeURIComponent(name)}`, { method: 'DELETE' });
    showToast(`Đã xóa danh tính ${name}`, '🗑️');
    loadIdentities();
  };

  window.renameIdentityPrompt = async function (oldName) {
    const newName = prompt(`Nhập tên mới cho "${oldName}":`, oldName);
    if (!newName || newName.trim() === oldName) return;
    const res = await fetch(`/api/identities/${encodeURIComponent(oldName)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_name: newName.trim() })
    });
    if (res.ok) {
      showToast(`Đã đổi tên thành ${newName.trim()}`, '✨');
      loadIdentities();
    } else {
      showToast('Không thể đổi tên (trùng hoặc không hợp lệ)', '⚠️');
    }
  };

  document.getElementById('btn-refresh-vault')?.addEventListener('click', loadIdentities);
  document.getElementById('btn-rebuild-vault')?.addEventListener('click', async () => {
    const btn = document.getElementById('btn-rebuild-vault');
    btn.disabled = true;
    btn.textContent = '⏳ Đang trích xuất CoreML...';
    try {
      const res = await fetch('/api/embeddings/rebuild', { method: 'POST' });
      const data = await res.json();
      if (data.ok) {
        playChime('verified');
        showToast(`Đã huấn luyện ${data.vectors} vector cho ${data.persons} người trong ${data.elapsed_sec}s!`, '⚡');
        loadIdentities();
      } else {
        showToast(data.error || 'Chưa có ảnh trong dataset/', '⚠️');
      }
    } finally {
      btn.disabled = false;
      btn.textContent = '⚡ Đồng bộ & Tối ưu toàn bộ Vector';
    }
  });

  // ================= AI IMAGE STUDIO (1:N & 1:1) =================
  async function inspectUploadedPhoto(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append('photo', file);
    showToast('Đang phân tích sinh trắc học bức ảnh...', '🔍');

    const res = await fetch('/api/studio/inspect', { method: 'POST', body: fd });
    const data = await res.json();
    const outWrap = document.getElementById('studio-inspect-output');
    if (!data.ok) {
      showToast(data.error || 'Lỗi phân tích ảnh', '⚠️');
      return;
    }

    outWrap.style.display = 'block';
    document.getElementById('studio-annotated-img').src = data.annotated_image;
    const cardsEl = document.getElementById('studio-faces-cards');

    if (data.face_count === 0) {
      cardsEl.innerHTML = `<div style="color:var(--accent-amber);padding:12px;">Không phát hiện khuôn mặt nào trong ảnh.</div>`;
      return;
    }

    playChime('recognize');
    cardsEl.innerHTML = data.faces
      .map((f) => {
        const simPct = (f.similarity * 100).toFixed(1);
        const genderAge = f.gender && f.age ? `${f.gender === 'M' ? 'Nam' : 'Nữ'} · ${f.age} tuổi` : 'N/A';
        return `
          <div class="identity-card">
            <div class="id-card-top">
              <img class="id-avatar" src="${f.avatar}" />
              <div>
                <div style="font-weight:800;font-size:15px;color:${f.is_known ? 'var(--accent-emerald)' : 'var(--accent-rose)'};">
                  #${f.face_index} ${f.name} (${simPct}%)
                </div>
                <div style="font-size:12px;color:var(--text-secondary);">${genderAge} · Pose: ${f.pose}</div>
                <div class="mono" style="font-size:11px;color:var(--text-muted);">
                  Y:${f.yaw}° P:${f.pitch}° · Quality:${f.quality.quality_score}%
                </div>
              </div>
            </div>
            ${!f.is_known ? `<button class="btn btn-sm btn-ghost" onclick="window.quickEnrollAvatar('${f.avatar}')">+ Đăng ký khuôn mặt này</button>` : ''}
          </div>
        `;
      })
      .join('');
  }

  window.quickEnrollAvatar = async function (b64DataUrl) {
    const name = prompt('Nhập tên cho khuôn mặt này để nạp ngay vào Kho Danh tính:');
    if (!name || !name.trim()) return;
    const res = await fetch('/api/enroll/frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: name.trim(), target_pose: 'Any', image: b64DataUrl })
    });
    const data = await res.json();
    if (data.ok) {
      playChime('verified');
      showToast(`Đã đăng ký nóng "${name.trim()}"! Phân tích lại ảnh để kiểm chứng.`, '🎉');
      loadIdentities();
    } else {
      showToast(data.reason || 'Ảnh quá nhỏ để đăng ký', '⚠️');
    }
  };

  document.getElementById('studio-inspect-input')?.addEventListener('change', (e) => inspectUploadedPhoto(e.target.files[0]));

  // 1:1 Verification preview & execution
  ['a', 'b'].forEach((slot) => {
    document.getElementById(`cmp-file-${slot}`)?.addEventListener('change', (e) => {
      const f = e.target.files[0];
      if (!f) return;
      const url = URL.createObjectURL(f);
      const img = document.getElementById(`cmp-preview-${slot}`);
      img.src = url;
      img.style.display = 'block';
      document.getElementById(`cmp-placeholder-${slot}`).style.display = 'none';
    });
  });

  document.getElementById('btn-run-compare')?.addEventListener('click', async () => {
    const fa = document.getElementById('cmp-file-a')?.files[0];
    const fb = document.getElementById('cmp-file-b')?.files[0];
    if (!fa || !fb) {
      showToast('Vui lòng chọn đủ cả Ảnh Khuôn mặt A và Ảnh Khuôn mặt B!', '⚠️');
      return;
    }
    const fd = new FormData();
    fd.append('photo_a', fa);
    fd.append('photo_b', fb);
    const res = await fetch('/api/studio/compare', { method: 'POST', body: fd });
    const data = await res.json();
    const box = document.getElementById('cmp-result-box');
    if (!data.ok) {
      showToast(data.error || 'Không tìm thấy khuôn mặt rõ ràng ở cả 2 ảnh', '⚠️');
      return;
    }
    box.style.display = 'block';
    const pct = Math.max(0, Math.min(100, data.similarity * 100));
    document.getElementById('cmp-sim-score').textContent = `${pct.toFixed(1)}%`;
    document.getElementById('cmp-sim-bar').style.width = `${pct}%`;
    const badge = document.getElementById('cmp-verdict-badge');
    badge.textContent = data.verdict;
    badge.className = 'status-pill ' + (data.is_match ? 'status-live' : 'status-fake');
    document.getElementById('cmp-meta-line').textContent =
      `512-D Cosine Similarity (Ngưỡng: ${Math.round(data.threshold * 100)}%) · Xử lý trong ${data.inference_ms} ms`;
    playChime(data.is_match ? 'verified' : 'warn');
  });

  // ================= DATASET INTELLIGENCE & AUDIT LOGS =================
  async function runDatasetScan(applyClean = false) {
    const container = document.getElementById('dataset-report-container');
    container.innerHTML = `<div style="text-align:center;padding:24px;color:var(--accent-cyan);">⏳ Đang quét toàn bộ Dataset bằng CoreML Neural Engine...</div>`;

    const res = await fetch('/api/dataset/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ apply_clean: applyClean })
    });
    const data = await res.json();

    if (!data.people || data.people.length === 0) {
      container.innerHTML = `<div style="text-align:center;padding:20px;color:var(--text-muted);">Thư mục dataset/ hiện chưa có dữ liệu. Hãy đăng ký danh tính ở tab Đăng ký FaceID trước.</div>`;
      return;
    }

    if (applyClean && data.removed_count > 0) {
      showToast(`Đã dọn sạch ${data.removed_count} ảnh lỗi/trùng lặp và tối ưu lại Vector!`, '🧹');
      loadIdentities();
    }

    const rowsHtml = data.people
      .map((p) => {
        const tot = Math.max(1, Object.values(p.poses).reduce((a, b) => a + b, 0));
        const colors = { Straight: '#10b981', Left: '#38bdf8', Right: '#6366f1', Up: '#f59e0b', Down: '#ec4899' };
        const bars = Object.entries(p.poses)
          .map(([k, cnt]) => `<div title="${k}: ${cnt}" style="width:${(cnt / tot) * 100}%;background:${colors[k]};"></div>`)
          .join('');
        const advice = p.diversity_ok
          ? `<span class="status-pill status-live">Đa dạng tốt</span>`
          : `<span class="status-pill status-warn">Thiếu góc: ${p.missing_poses.join(', ') || 'Cần thêm ảnh'}</span>`;

        return `
          <tr>
            <td><strong>${p.person}</strong></td>
            <td class="mono">${p.valid_files} / ${p.total_files}</td>
            <td>
              <div class="pose-stack-bar">${bars}</div>
              <div class="mono" style="font-size:10.5px;color:var(--text-muted);margin-top:4px;">
                Thẳng:${p.poses.Straight} · Trái:${p.poses.Left} · Phải:${p.poses.Right} · Ngẩng:${p.poses.Up} · Cúi:${p.poses.Down}
              </div>
            </td>
            <td>${advice}</td>
          </tr>
        `;
      })
      .join('');

    const flaggedHtml = data.flagged_total > 0
      ? `<div style="margin-top:16px;padding:14px;border-radius:12px;background:rgba(245,158,11,0.09);border:1px solid rgba(245,158,11,0.3);">
           <div style="font-weight:700;color:var(--accent-amber);margin-bottom:8px;">⚠️ Phát hiện ${data.flagged_total} ảnh mờ / trùng lặp / thiếu sáng:</div>
           <div style="display:flex;gap:10px;overflow-x:auto;">
             ${data.flagged.map((fl) => `
               <div style="min-width:110px;font-size:11px;background:var(--bg-input);padding:6px;border-radius:8px;">
                 ${fl.thumbnail ? `<img src="${fl.thumbnail}" style="width:100%;height:64px;object-fit:cover;border-radius:6px;" />` : ''}
                 <div style="font-weight:700;margin-top:4px;">${fl.person}</div>
                 <div style="color:var(--accent-rose);">${fl.issue}</div>
               </div>
             `).join('')}
           </div>
         </div>`
      : `<div style="margin-top:12px;color:var(--accent-emerald);font-size:13px;font-weight:700;">✅ 100% ảnh trong Dataset đều đạt chuẩn độ nét & không trùng lặp!</div>`;

    container.innerHTML = `
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Danh tính</th><th>Ảnh Hợp lệ</th><th>Phân bố 5 Góc mặt 3D</th><th>Đánh giá AI</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      ${flaggedHtml}
    `;
  }

  document.getElementById('btn-analyze-dataset')?.addEventListener('click', () => runDatasetScan(false));
  document.getElementById('btn-clean-dataset')?.addEventListener('click', () => {
    if (confirm('Tự động xóa các ảnh bị mờ, không có khuôn mặt hoặc trùng lặp >96.5% và huấn luyện lại Vector?')) {
      runDatasetScan(true);
    }
  });

  async function loadAuditLogs() {
    const search = document.getElementById('log-search-input')?.value || '';
    const liveness = document.getElementById('log-filter-liveness')?.value || '';
    const res = await fetch(`/api/logs?search=${encodeURIComponent(search)}&liveness=${encodeURIComponent(liveness)}&limit=60`);
    const data = await res.json();
    const tbody = document.getElementById('audit-logs-tbody');
    if (!tbody) return;

    if (!data.items || data.items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:22px;">Không có bản ghi nào khớp bộ lọc.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.items
      .map((r) => {
        const snap = r.snapshot
          ? `<img src="${r.snapshot}" style="width:36px;height:36px;border-radius:8px;object-fit:cover;" />`
          : `<div style="width:36px;height:36px;border-radius:8px;background:var(--bg-input);display:grid;place-items:center;">👤</div>`;
        const liveCls = r.liveness === 'LIVE' ? 'status-live' : 'status-fake';
        const timeStr = (r.timestamp || '').replace('T', ' ');
        const ageGen = r.gender && r.age ? `${r.gender} · ${r.age}` : '--';
        return `
          <tr>
            <td>${snap}</td>
            <td class="mono" style="font-size:12px;">${timeStr}</td>
            <td><strong>${r.name}</strong></td>
            <td class="mono">${Math.round((r.similarity || 0) * 100)}%</td>
            <td><span class="status-pill ${liveCls}">${r.liveness}</span></td>
            <td class="mono" style="font-size:12px;">${r.pose || 'Straight'} (${(r.yaw || 0).toFixed(0)}°)</td>
            <td>${ageGen}</td>
            <td><span class="signal-tag">${r.event_type || 'RECOGNITION'}</span></td>
          </tr>
        `;
      })
      .join('');
  }

  document.getElementById('log-search-input')?.addEventListener('input', loadAuditLogs);
  document.getElementById('log-filter-liveness')?.addEventListener('change', loadAuditLogs);
  document.getElementById('btn-clear-logs')?.addEventListener('click', async () => {
    if (!confirm('Xóa toàn bộ lịch sử nhật ký nhận diện?')) return;
    await fetch('/api/logs/clear', { method: 'POST' });
    loadAuditLogs();
    refreshDashboardAnalytics();
    showToast('Đã xóa lịch sử nhật ký', '🗑️');
  });

  // ================= PERIODIC ANALYTICS SYNC =================
  async function refreshDashboardAnalytics() {
    try {
      const res = await fetch('/api/analytics?limit=12');
      const data = await res.json();
      document.getElementById('kpi-total-logs').textContent = data.total_logs || 0;
      document.getElementById('kpi-today-logs').textContent = data.today_logs || 0;
      document.getElementById('kpi-spoofs').textContent = data.spoof_alerts || 0;

      const feedEl = document.getElementById('live-feed-list');
      if (feedEl && data.recent_items && data.recent_items.length > 0) {
        feedEl.innerHTML = data.recent_items
          .slice(0, 8)
          .map((item) => {
            const avatar = item.snapshot || 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="40" height="40" fill="%231e293b"/></svg>';
            const ts = (item.timestamp || '').split('T')[1] || item.timestamp;
            const liveCls = item.liveness === 'LIVE' ? 'status-live' : 'status-fake';
            return `
              <div class="feed-item">
                <img class="feed-avatar" src="${avatar}" alt="${item.name}" />
                <div class="feed-meta">
                  <div class="feed-name">${item.name} <span class="mono" style="color:var(--accent-cyan);font-size:11.5px;">${Math.round((item.similarity || 0) * 100)}%</span></div>
                  <div class="feed-sub mono">${ts} · ${item.pose || 'Straight'}</div>
                </div>
                <span class="status-pill ${liveCls}" style="font-size:10px;padding:2px 7px;">${item.liveness}</span>
              </div>
            `;
          })
          .join('');
      }
    } catch (_) {}
  }

  // ================= UI EVENT BINDINGS =================
  document.getElementById('btn-toggle-cam')?.addEventListener('click', () => {
    if (state.cameraActive) stopCamera();
    else startCamera();
  });
  document.getElementById('btn-hero-start-cam')?.addEventListener('click', startCamera);

  document.getElementById('camera-source-select')?.addEventListener('change', (e) => {
    state.cameraSource = e.target.value;
    if (state.cameraActive) startCamera();
  });

  document.getElementById('webcam-device-select')?.addEventListener('change', () => {
    if (state.cameraActive && state.cameraSource === 'webrtc') startCamera();
  });

  document.getElementById('btn-mirror')?.addEventListener('click', () => {
    state.mirrored = !state.mirrored;
    liveVideo.classList.toggle('mirrored', state.mirrored);
  });

  document.getElementById('btn-snapshot')?.addEventListener('click', () => {
    if (!state.cameraActive || state.cameraSource !== 'webrtc') {
      showToast('Bật Camera WebRTC để chụp ảnh Snapshot kèm HUD!', '📸');
      return;
    }
    const snapCvs = document.createElement('canvas');
    snapCvs.width = hudCanvas.width;
    snapCvs.height = hudCanvas.height;
    const sctx = snapCvs.getContext('2d');
    if (state.mirrored) {
      sctx.save();
      sctx.scale(-1, 1);
      sctx.drawImage(liveVideo, -snapCvs.width, 0, snapCvs.width, snapCvs.height);
      sctx.restore();
    } else {
      sctx.drawImage(liveVideo, 0, 0, snapCvs.width, snapCvs.height);
    }
    sctx.drawImage(hudCanvas, 0, 0);
    const link = document.createElement('a');
    link.download = `aura_snapshot_${Date.now()}.png`;
    link.href = snapCvs.toDataURL('image/png');
    link.click();
    playChime('step');
  });

  // Mode & HUD style pills
  document.querySelectorAll('#vision-mode-pills .pill-toggle').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#vision-mode-pills .pill-toggle').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeMode = btn.dataset.mode;
      fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ active_mode: state.activeMode })
      });
    });
  });

  document.querySelectorAll('#hud-style-pills .pill-toggle').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#hud-style-pills .pill-toggle').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.hudStyle = btn.dataset.hud;
      fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ hud_style: state.hudStyle })
      });
    });
  });

  // Live AI Tuning controls
  document.getElementById('slider-sim-thresh')?.addEventListener('input', (e) => {
    document.getElementById('val-sim-thresh').textContent = `${e.target.value}%`;
  });
  document.getElementById('slider-sim-thresh')?.addEventListener('change', (e) => {
    fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sim_threshold: Number(e.target.value) / 100 })
    });
    showToast(`Đã cập nhật ngưỡng nhận diện: ${e.target.value}%`, '🎛️');
  });

  document.getElementById('select-strictness')?.addEventListener('change', (e) => {
    fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ liveness_strictness: e.target.value })
    });
  });

  document.getElementById('select-det-res')?.addEventListener('change', (e) => {
    const res = Number(e.target.value);
    document.getElementById('det-res-badge').textContent = `${res}px`;
    fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ det_resolution: res })
    });
  });

  // Header controls
  document.getElementById('btn-theme')?.addEventListener('click', () => {
    state.theme = state.theme === 'dark' ? 'light' : 'dark';
    applyTheme();
  });

  document.getElementById('btn-lang')?.addEventListener('click', () => {
    state.lang = state.lang === 'vi' ? 'en' : 'vi';
    applyLanguage();
  });

  document.getElementById('btn-sound')?.addEventListener('click', () => {
    state.soundEnabled = !state.soundEnabled;
    localStorage.setItem('aura_sound', state.soundEnabled ? '1' : '0');
    document.getElementById('sound-icon').textContent = state.soundEnabled ? '🔊' : '🔇';
    document.getElementById('btn-sound').classList.toggle('active-chip', state.soundEnabled);
    if (state.soundEnabled) playChime('step');
  });

  // ================= BOOTSTRAP =================
  async function initApp() {
    applyTheme();
    applyLanguage();
    document.getElementById('sound-icon').textContent = state.soundEnabled ? '🔊' : '🔇';
    document.getElementById('btn-sound').classList.toggle('active-chip', state.soundEnabled);

    populateCameraDevices();
    renderHudLoop();
    drawEarSparkline();

    try {
      const res = await fetch('/api/system');
      const sys = await res.json();
      if (sys.ok) {
        document.getElementById('hw-accel-short').textContent = sys.accelerator_short;
        document.getElementById('hw-os-info').textContent = `${sys.hardware.os} · 512-D`;
        document.getElementById('kpi-identities').textContent = sys.enrolled_count || 0;
        document.getElementById('nav-id-count').textContent = sys.enrolled_count || 0;
        document.getElementById('kpi-vectors').textContent = sys.vector_count || 0;
      }
    } catch (_) {}

    loadIdentities();
    refreshDashboardAnalytics();
    setInterval(refreshDashboardAnalytics, 3500);

    if (state.currentTab !== 'live') {
      window.switchTab(state.currentTab);
    }
  }

  initApp();
})();
