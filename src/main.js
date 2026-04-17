import './style.css'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

const video = document.getElementById('webcam');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const loading = document.getElementById('loading');

let handLandmarker = undefined;
let webcamRunning = false;
let lastVideoTime = -1;
let results = undefined;

// Configure canvas dimensions
function resizeCanvas() {
  canvasElement.width = window.innerWidth;
  canvasElement.height = window.innerHeight;
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

// ==========================================
// PHYSICS ENGINE (Elastic Strings)
// ==========================================
class Point {
  constructor(x, y, isFixed = false) {
    this.x = x;
    this.y = y;
    this.originX = x;
    this.originY = y;
    this.vx = 0;
    this.vy = 0;
    this.isFixed = isFixed;
    this.mass = 1;
  }

  update(damping, tension) {
    if (this.isFixed) return;

    // Spring force towards original position
    const dx = this.originX - this.x;
    const dy = this.originY - this.y;

    const ax = dx * tension;
    const ay = dy * tension;

    this.vx += ax;
    this.vy += ay;

    this.vx *= damping;
    this.vy *= damping;

    this.x += this.vx;
    this.y += this.vy;
  }
}

class ElasticString {
  constructor(startX, startY, endX, endY, numPoints = 20) {
    this.points = [];
    this.tension = 0.05;
    this.damping = 0.9;
    
    for (let i = 0; i < numPoints; i++) {
      const t = i / (numPoints - 1);
      const x = startX + (endX - startX) * t;
      const y = startY + (endY - startY) * t;
      this.points.push(new Point(x, y, i === 0 || i === numPoints - 1));
    }
  }

  update() {
    // Update individual points towards their origins
    for (const point of this.points) {
      point.update(this.damping, this.tension);
    }
    
    // Smooth out the string by pulling points towards neighbors
    for (let i = 1; i < this.points.length - 1; i++) {
      const prev = this.points[i - 1];
      const curr = this.points[i];
      const next = this.points[i + 1];

      const avgX = (prev.x + next.x) / 2;
      const avgY = (prev.y + next.y) / 2;

      curr.vx += (avgX - curr.x) * 0.1;
      curr.vy += (avgY - curr.y) * 0.1;
    }
  }

  draw(ctx) {
    ctx.beginPath();
    ctx.moveTo(this.points[0].x, this.points[0].y);
    for (let i = 1; i < this.points.length; i++) {
      ctx.lineTo(this.points[i].x, this.points[i].y);
    }
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 4;
    ctx.stroke();
  }

  interact(pinchX, pinchY, isPinching) {
    if (!isPinching) return;

    let closestPoint = null;
    let minDist = 50; // Interaction radius

    for (let i = 1; i < this.points.length - 1; i++) {
      const p = this.points[i];
      const dist = Math.hypot(p.x - pinchX, p.y - pinchY);
      if (dist < minDist) {
        minDist = dist;
        closestPoint = p;
      }
    }

    if (closestPoint) {
      // Pull the point to the pinch location
      closestPoint.x = pinchX;
      closestPoint.y = pinchY;
      closestPoint.vx = 0;
      closestPoint.vy = 0;
    }
  }
}

// Create some strings (vertical harp-like)
const strings = [];
const numStrings = 5;
for (let i = 0; i < numStrings; i++) {
  const x = window.innerWidth * (0.2 + (i * 0.15));
  strings.push(new ElasticString(x, window.innerHeight * 0.1, x, window.innerHeight * 0.9, 30));
}

// ==========================================
// MEDIAPIPE INITIALIZATION
// ==========================================
const createHandLandmarker = async () => {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
  );
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2
  });
  
  loading.style.display = 'none';
  enableCam();
};

createHandLandmarker();

// ==========================================
// WEBCAM & RENDERING
// ==========================================
function enableCam() {
  if (!handLandmarker) return;

  const constraints = { video: true };

  navigator.mediaDevices.getUserMedia(constraints).then((stream) => {
    video.srcObject = stream;
    video.addEventListener("loadeddata", predictWebcam);
  });
}

async function predictWebcam() {
  canvasElement.width = window.innerWidth;
  canvasElement.height = window.innerHeight;
  
  let startTimeMs = performance.now();
  if (lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;
    results = handLandmarker.detectForVideo(video, startTimeMs);
  }

  canvasCtx.save();
  canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

  // Calculate object-fit: cover dimensions to prevent video distortion (keeps face clear)
  const canvasRatio = canvasElement.width / canvasElement.height;
  const videoRatio = video.videoWidth / video.videoHeight;

  let drawWidth = canvasElement.width;
  let drawHeight = canvasElement.height;
  let offsetX = 0;
  let offsetY = 0;

  if (videoRatio > canvasRatio) {
    // Video is proportionally wider than the canvas
    drawHeight = canvasElement.height;
    drawWidth = video.videoWidth * (canvasElement.height / video.videoHeight);
    offsetX = (canvasElement.width - drawWidth) / 2;
  } else {
    // Canvas is proportionally wider than the video
    drawWidth = canvasElement.width;
    drawHeight = video.videoHeight * (canvasElement.width / video.videoWidth);
    offsetY = (canvasElement.height - drawHeight) / 2;
  }

  // Draw webcam feed to canvas using the correct aspect ratio
  canvasCtx.drawImage(video, offsetX, offsetY, drawWidth, drawHeight);

  // Process Hand Landmarks
  if (results.landmarks) {
    for (const landmarks of results.landmarks) {
      // Get Thumb tip (4) and Index finger tip (8)
      const thumbTip = landmarks[4];
      const indexTip = landmarks[8];

      // Convert normalized coordinates to the appropriately scaled/offset canvas coordinates
      const tX = offsetX + thumbTip.x * drawWidth;
      const tY = offsetY + thumbTip.y * drawHeight;
      const iX = offsetX + indexTip.x * drawWidth;
      const iY = offsetY + indexTip.y * drawHeight;

      // Calculate distance between thumb and index finger
      const dist = Math.hypot(tX - iX, tY - iY);
      const isPinching = dist < 40; // Pinch threshold

      // Midpoint of pinch
      const pinchX = (tX + iX) / 2;
      const pinchY = (tY + iY) / 2;

      // Draw hand landmarks for visual feedback
      canvasCtx.fillStyle = isPinching ? 'red' : 'rgba(0, 255, 0, 0.5)';
      for (const lm of landmarks) {
        canvasCtx.beginPath();
        canvasCtx.arc(offsetX + lm.x * drawWidth, offsetY + lm.y * drawHeight, 4, 0, 2 * Math.PI);
        canvasCtx.fill();
      }
      
      // Draw a line connecting thumb and index
      canvasCtx.beginPath();
      canvasCtx.moveTo(tX, tY);
      canvasCtx.lineTo(iX, iY);
      canvasCtx.strokeStyle = isPinching ? 'red' : 'green';
      canvasCtx.lineWidth = 2;
      canvasCtx.stroke();

      // Interact with strings
      for (const s of strings) {
        s.interact(pinchX, pinchY, isPinching);
      }
    }
  }

  // Update and draw strings
  for (const s of strings) {
    s.update();
    s.draw(canvasCtx);
  }

  canvasCtx.restore();

  // Call this function again to keep predicting when the browser is ready.
  window.requestAnimationFrame(predictWebcam);
}
