import { useCallback, useEffect, useRef, useState } from "react";

export type CameraState = "starting" | "on" | "denied" | "missing" | "off";

const CAPTURE_WIDTH = 640;

export function useCamera(enabled = true) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [state, setState] = useState<CameraState>("starting");
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState<string>("");
  const [cameraFps, setCameraFps] = useState<number | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    setCameraFps(null);
    if (state !== "on" || !video?.requestVideoFrameCallback) return;
    let first: VideoFrameCallbackMetadata | undefined;
    const sample: VideoFrameRequestCallback = (_, frame) => {
      if (!first) first = frame;
      const elapsed = frame.presentationTime - first.presentationTime;
      if (elapsed >= 1000) {
        setCameraFps(Math.round((frame.presentedFrames - first.presentedFrames) * 1000 / elapsed));
        first = frame;
      }
      callback = video.requestVideoFrameCallback(sample);
    };
    let callback = video.requestVideoFrameCallback(sample);
    return () => video.cancelVideoFrameCallback(callback);
  }, [state, deviceId]);

  useEffect(() => {
    if (!enabled) {
      setState("off");
      return;
    }
    let stream: MediaStream | null = null;
    let cancelled = false;
    setState("starting");
    navigator.mediaDevices
      ?.getUserMedia({
        video: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          width: { ideal: CAPTURE_WIDTH },
          frameRate: { ideal: 30 },
        },
        audio: false,
      })
      .then(async (media) => {
        if (cancelled) {
          media.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = media;
        const video = videoRef.current;
        if (video) {
          video.srcObject = media;
          await video.play().catch(() => undefined);
        }
        setState("on");
        const all = await navigator.mediaDevices.enumerateDevices();
        setDevices(all.filter((d) => d.kind === "videoinput"));
      })
      .catch((error: DOMException) => {
        if (!cancelled) setState(error?.name === "NotAllowedError" ? "denied" : "missing");
      });
    if (!navigator.mediaDevices) setState("missing");
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, [enabled, deviceId]);

  /** Chụp frame hiện tại (rộng 640 px) thành JPEG. */
  const capture = useCallback(async (quality = 0.75): Promise<Blob | null> => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth) return null;
    const canvas = (canvasRef.current ??= document.createElement("canvas"));
    const scale = Math.min(1, CAPTURE_WIDTH / video.videoWidth);
    const width = Math.round(video.videoWidth * scale);
    const height = Math.round(video.videoHeight * scale);
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  }, []);

  return { videoRef, state, devices, deviceId, setDeviceId, capture, cameraFps };
}
