const $ = (id) => document.getElementById(id);
const STORAGE_KEY = "reconhecimento-facial-browser-v1";
const THRESHOLD_KEY = `${STORAGE_KEY}-threshold`;
const MODEL_URL = "https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@0.22.2/weights";
const video = $("video");
const uploadedImage = $("uploaded-image");
const overlay = $("overlay");
const overlayContext = overlay.getContext("2d");
const storedThreshold = Number(localStorage.getItem(THRESHOLD_KEY));
const state = {
  stream: null,
  facingMode: "user",
  source: "none",
  uploadedUrl: null,
  modelsReady: false,
  analyzing: false,
  enrolling: false,
  timer: null,
  threshold: Number.isFinite(storedThreshold) && storedThreshold >= 0.3 && storedThreshold <= 0.9
    ? storedThreshold
    : 0.6,
  people: [],
  detections: [],
};

function showMessage(message, kind = "") {
  $("result-text").textContent = message;
  $("result").className = `result ${kind}`;
}

function updateCameraControls(active) {
  $("start-camera").hidden = active;
  $("stop-camera").hidden = !active;
  $("switch-camera").hidden = !active;
  $("camera-status").classList.toggle("is-live", active);
  $("camera-status").lastChild.textContent = active ? " Câmera ativa" : " Câmera desligada";
}

function getSource() {
  return state.source === "upload" ? uploadedImage : video;
}

function getSourceDimensions(source = getSource()) {
  return source === uploadedImage
    ? { width: source.naturalWidth, height: source.naturalHeight }
    : { width: source.videoWidth, height: source.videoHeight };
}

function readPeople() {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (!saved) return [];
  const people = JSON.parse(saved);
  if (!Array.isArray(people)) throw new Error("A base local de cadastros está inválida.");
  for (const person of people) {
    if (
      typeof person.name !== "string"
      || !Array.isArray(person.descriptors)
      || person.descriptors.some(
        (descriptor) => !Array.isArray(descriptor)
          || descriptor.length !== 128
          || descriptor.some((value) => !Number.isFinite(value)),
      )
    ) {
      throw new Error("Há um cadastro local inválido. Apague os dados do site e tente novamente.");
    }
  }
  return people;
}

function savePeople() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.people));
  renderPeople();
}

function distanceBetween(left, right) {
  return faceapi.euclideanDistance(new Float32Array(left), new Float32Array(right));
}

function findBestMatch(descriptor) {
  let bestName = null;
  let bestDistance = Infinity;
  for (const person of state.people) {
    for (const reference of person.descriptors) {
      const distance = distanceBetween(descriptor, reference);
      if (distance < bestDistance) {
        bestDistance = distance;
        bestName = person.name;
      }
    }
  }
  if (!bestName) return { name: null, distance: null };
  return {
    name: bestDistance <= state.threshold ? bestName : null,
    distance: bestDistance,
  };
}

function renderDetections(detections) {
  const { width, height } = getSourceDimensions();
  if (!width || !height) return;
  overlay.width = width;
  overlay.height = height;
  overlayContext.clearRect(0, 0, width, height);
  overlayContext.lineWidth = Math.max(2, width / 300);
  overlayContext.font = `600 ${Math.max(14, width / 38)}px system-ui`;

  const results = detections.map((detection) => {
    const match = findBestMatch(detection.descriptor);
    const box = detection.detection.box;
    const color = match.name ? "#42a06e" : "#c45c3d";
    const label = match.distance === null
      ? "Sem referências"
      : match.name
        ? `${match.name} · d ${match.distance.toFixed(2)}`
        : `Não cadastrado · d ${match.distance.toFixed(2)}`;
    overlayContext.strokeStyle = color;
    overlayContext.strokeRect(box.x, box.y, box.width, box.height);
    const labelWidth = overlayContext.measureText(label).width + 16;
    const labelHeight = Math.max(25, width / 34);
    const labelY = Math.max(0, box.y - labelHeight);
    overlayContext.fillStyle = color;
    overlayContext.fillRect(box.x, labelY, labelWidth, labelHeight);
    overlayContext.fillStyle = "#fff";
    overlayContext.fillText(label, box.x + 8, labelY + labelHeight * 0.68);
    return { name: match.name, distance: match.distance };
  });

  $("frame-count").textContent = `${detections.length} ${detections.length === 1 ? "rosto" : "rostos"}`;
  $("frame-count").hidden = false;
  if (!detections.length) {
    showMessage("Nenhum rosto detectado — ajuste a posição ou a iluminação.");
    return;
  }
  const best = results.find((result) => result.name) || results[0];
  if (best.name) {
    showMessage(`Correspondência provável: ${best.name} · distância ${best.distance.toFixed(2)}`, "match");
  } else if (best.distance === null) {
    showMessage(`Detectado ${detections.length === 1 ? "um rosto" : `${detections.length} rostos`}. Cadastre referências para comparar.`);
  } else {
    showMessage(`Rosto não cadastrado · distância ${best.distance.toFixed(2)}`, "unmatched");
  }
}

async function detectFaces(source = getSource()) {
  if (!state.modelsReady) throw new Error("Os modelos ainda estão carregando.");
  const { width, height } = getSourceDimensions(source);
  if (!width || !height) return [];
  return faceapi
    .detectAllFaces(
      source,
      new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 }),
    )
    .withFaceLandmarks()
    .withFaceDescriptors();
}

async function analyzeSource(source = getSource()) {
  if (state.analyzing) return;
  state.analyzing = true;
  try {
    state.detections = await detectFaces(source);
    renderDetections(state.detections);
  } finally {
    state.analyzing = false;
  }
}

async function cameraLoop() {
  if (!state.stream) return;
  try {
    if (!state.enrolling) await analyzeSource(video);
  } catch (error) {
    showMessage(error.message);
  } finally {
    if (state.stream) state.timer = window.setTimeout(cameraLoop, 550);
  }
}

async function startCamera() {
  stopCamera();
  clearUploadedImage();
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage("Este navegador não permite acesso à câmera. Escolha uma imagem ou use HTTPS.");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.source = "camera";
    video.srcObject = state.stream;
    video.hidden = false;
    $("empty-state").hidden = true;
    await video.play();
    updateCameraControls(true);
    state.timer = window.setTimeout(cameraLoop, 150);
  } catch (error) {
    state.stream = null;
    updateCameraControls(false);
    showMessage(error.name === "NotAllowedError"
      ? "Permita o acesso à câmera nas configurações do navegador."
      : "Não foi possível iniciar a câmera. Escolha uma imagem ou verifique as permissões.");
  }
}

function stopCamera() {
  window.clearTimeout(state.timer);
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  video.srcObject = null;
  video.hidden = true;
  updateCameraControls(false);
  if (state.source === "camera") {
    state.source = "none";
    state.detections = [];
    overlayContext.clearRect(0, 0, overlay.width, overlay.height);
    $("frame-count").hidden = true;
    $("download-result").hidden = true;
    $("empty-state").hidden = false;
    showMessage("Câmera desligada");
  }
}

function clearUploadedImage() {
  if (state.uploadedUrl) URL.revokeObjectURL(state.uploadedUrl);
  state.uploadedUrl = null;
  uploadedImage.removeAttribute("src");
  uploadedImage.hidden = true;
  state.detections = [];
  state.source = state.stream ? "camera" : "none";
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  $("frame-count").hidden = true;
  $("download-result").hidden = true;
  $("clear-image").hidden = true;
  $("empty-state").hidden = Boolean(state.stream);
}

async function setUploadedImage(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showMessage("Formato inválido. Escolha uma imagem JPG, PNG ou WEBP.");
    return;
  }
  if (file.size > 12 * 1024 * 1024) {
    showMessage("A imagem excede o limite de 12 MB.");
    return;
  }
  stopCamera();
  clearUploadedImage();
  state.source = "upload";
  state.uploadedUrl = URL.createObjectURL(file);
  uploadedImage.src = state.uploadedUrl;
  uploadedImage.hidden = false;
  $("empty-state").hidden = true;
  $("clear-image").hidden = false;
  uploadedImage.onload = async () => {
    try {
      state.detections = await detectFaces(uploadedImage);
      renderDetections(state.detections);
      $("download-result").hidden = false;
    } catch (error) {
      showMessage(error.message);
    }
  };
}

function renderPeople() {
  const list = $("people-list");
  list.replaceChildren();
  $("people-count").textContent = state.people.length;
  if (!state.people.length) {
    const empty = document.createElement("li");
    empty.className = "empty-list";
    empty.textContent = "Nenhum rosto cadastrado.";
    list.append(empty);
    return;
  }
  state.people.forEach((person) => {
    const item = document.createElement("li");
    const info = document.createElement("div");
    info.className = "person-info";
    const avatar = document.createElement("span");
    avatar.className = "person-avatar";
    avatar.textContent = person.name.slice(0, 1).toLocaleUpperCase();
    const meta = document.createElement("div");
    meta.className = "person-meta";
    const name = document.createElement("div");
    name.className = "person-name";
    name.textContent = person.name;
    const samples = document.createElement("div");
    samples.className = "person-samples";
    samples.textContent = `${person.descriptors.length} ${person.descriptors.length === 1 ? "amostra" : "amostras"}`;
    meta.append(name, samples);
    info.append(avatar, meta);

    const remove = document.createElement("button");
    remove.className = "delete-person";
    remove.type = "button";
    remove.textContent = "Apagar";
    remove.setAttribute("aria-label", `Apagar cadastro de ${person.name}`);
    remove.addEventListener("click", () => {
      if (!window.confirm(`Apagar o cadastro de "${person.name}" deste navegador?`)) return;
      state.people = state.people.filter((entry) => entry !== person);
      savePeople();
      if (state.detections.length) renderDetections(state.detections);
    });
    item.append(info, remove);
    list.append(item);
  });
}

async function captureDescriptors() {
  if (state.source === "upload") {
    if (state.detections.length !== 1) {
      throw new Error("A imagem precisa mostrar exatamente um rosto para o cadastro.");
    }
    return [Array.from(state.detections[0].descriptor)];
  }
  if (!state.stream || !video.videoWidth) {
    throw new Error("Ative a câmera ou escolha uma imagem com um rosto.");
  }

  const descriptors = [];
  state.enrolling = true;
  try {
    for (let index = 0; index < 5; index += 1) {
      $("enroll-message").textContent = `Capturando ${index + 1} de 5 — mova levemente o rosto.`;
      const detections = await detectFaces(video);
      if (detections.length !== 1) {
        throw new Error("Cada captura precisa mostrar exatamente um rosto. Tente novamente.");
      }
      descriptors.push(Array.from(detections[0].descriptor));
      if (index < 4) await new Promise((resolve) => window.setTimeout(resolve, 450));
    }
  } finally {
    state.enrolling = false;
  }
  return descriptors;
}

function drawDownloadImage() {
  const source = getSource();
  const { width, height } = getSourceDimensions(source);
  if (!width || !height) throw new Error("Não há imagem para baixar.");
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.drawImage(source, 0, 0, width, height);
  context.lineWidth = Math.max(2, width / 300);
  context.font = `600 ${Math.max(14, width / 38)}px system-ui`;
  state.detections.forEach((detection) => {
    const match = findBestMatch(detection.descriptor);
    const box = detection.detection.box;
    const color = match.name ? "#42a06e" : "#c45c3d";
    const label = match.distance === null
      ? "Sem referências"
      : match.name
        ? `${match.name} · d ${match.distance.toFixed(2)}`
        : `Não cadastrado · d ${match.distance.toFixed(2)}`;
    context.strokeStyle = color;
    context.strokeRect(box.x, box.y, box.width, box.height);
    const labelHeight = Math.max(25, width / 34);
    const labelWidth = context.measureText(label).width + 16;
    const labelY = Math.max(0, box.y - labelHeight);
    context.fillStyle = color;
    context.fillRect(box.x, labelY, labelWidth, labelHeight);
    context.fillStyle = "#fff";
    context.fillText(label, box.x + 8, labelY + labelHeight * 0.68);
  });
  return canvas;
}

async function downloadResult() {
  try {
    const canvas = drawDownloadImage();
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) throw new Error("Não foi possível criar a imagem para baixar.");
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "resultado.jpg";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    showMessage(error.message);
  }
}

async function boot() {
  try {
    state.people = readPeople();
    renderPeople();
    $("tolerance").value = state.threshold;
    $("tolerance-value").value = state.threshold.toFixed(2);
    $("result-text").textContent = "Carregando modelos de reconhecimento...";
    await Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
      faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
      faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
    ]);
    state.modelsReady = true;
    showMessage("Modelos prontos. Ative a câmera ou escolha uma imagem.");
    if (state.source === "upload" && uploadedImage.complete) {
      state.detections = await detectFaces(uploadedImage);
      renderDetections(state.detections);
    }
  } catch (error) {
    showMessage(`Não foi possível iniciar o reconhecimento: ${error.message}`);
    $("start-camera").disabled = true;
    $("image-input").disabled = true;
  }
}

$("start-camera").addEventListener("click", startCamera);
$("stop-camera").addEventListener("click", stopCamera);
$("switch-camera").addEventListener("click", async () => {
  state.facingMode = state.facingMode === "user" ? "environment" : "user";
  await startCamera();
});
$("image-input").addEventListener("change", (event) => {
  setUploadedImage(event.target.files[0]);
  event.target.value = "";
});
$("clear-image").addEventListener("click", () => {
  clearUploadedImage();
  showMessage(state.stream ? "Câmera ativa" : "Aguardando uma imagem");
});
$("download-result").addEventListener("click", downloadResult);
$("enroll-toggle").addEventListener("click", () => {
  $("enroll-form").hidden = !$("enroll-form").hidden;
  if (!$("enroll-form").hidden) $("person-name").focus();
});
$("enroll-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("enroll-submit");
  const message = $("enroll-message");
  const name = $("person-name").value.trim();
  if (!name || name.length > 40) {
    message.textContent = "Informe um nome fictício com até 40 caracteres.";
    return;
  }
  if (!$("consent").checked) {
    message.textContent = "É necessária a autorização do participante.";
    return;
  }

  button.disabled = true;
  message.textContent = "Preparando o cadastro...";
  try {
    const descriptors = await captureDescriptors();
    const existing = state.people.find(
      (person) => person.name.toLocaleLowerCase() === name.toLocaleLowerCase(),
    );
    if (existing) existing.descriptors.push(...descriptors);
    else state.people.push({ name, descriptors });
    savePeople();
    message.textContent = `${name} cadastrado com ${descriptors.length} amostra(s) neste navegador.`;
    $("person-name").value = "";
    $("consent").checked = false;
    if (state.detections.length) renderDetections(state.detections);
  } catch (error) {
    message.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
$("tolerance").addEventListener("input", (event) => {
  state.threshold = Number(event.target.value);
  $("tolerance-value").value = state.threshold.toFixed(2);
  localStorage.setItem(THRESHOLD_KEY, state.threshold);
  if (state.detections.length) renderDetections(state.detections);
});

boot();
