"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import type { JobView, Review, WorkspaceAccess, WorkspaceSnapshot } from "@/lib/workspace-types";
import { EMPTY_OPERATIONS, type OperationsSnapshot } from "@/lib/operations-types";
import type { PublicDemoResult } from "@/lib/public-demo";

const ACCESS_KEY = "campus-trace-workspace-v1";
const GUEST_KEY = "campus-trace-viewed-job";
type ReplayScene = "muvi" | "comparison" | "mall" | "campus" | "two-cameras" | "school" | "school-color-lab" | "school-hsv" | "school-hsv-adjusted" | "school-opencv-ml";
type Selection = { trackKey: string; cameraId: string; seconds: number; revision: number; trackId?: number } | null;
type State = {
  access: WorkspaceAccess | null; data: WorkspaceSnapshot | null; jobId: string; job: JobView | null; notes: Review[];
  replay: boolean; loading: boolean; error: string; online: boolean | null; selection: Selection;
  operations: OperationsSnapshot; operationsLoading: boolean; refreshOperations: () => Promise<void>; operate: (body: unknown) => Promise<void>;
  searchOpen: boolean; setSearchOpen: (value: boolean) => void;
  setSelection: (value: Selection) => void; setError: (message: string) => void;
  create: (name: string) => Promise<void>; restore: (value: WorkspaceAccess) => Promise<void>;
  refresh: () => Promise<void>; mutate: (body: unknown) => Promise<void>; selectJob: (id: string) => void;
  showReplay: (scene?: ReplayScene) => Promise<void>; refreshJob: () => Promise<void>; jobAction: (method: "POST" | "DELETE") => Promise<void>;
  closeReplay: () => void;
  openGuest: (job: WorkspaceAccess) => Promise<void>;
  attach: (job: WorkspaceAccess, name: string, cameraIds?: Record<string, string>) => Promise<void>;
};
const Context = createContext<State | null>(null);
export function useWorkspace() {
  const context = useContext(Context);
  if (!context) throw new Error("WorkspaceProvider missing");
  return context;
}
export async function jsonApi<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, { ...init, cache: "no-store", signal: init.signal ?? AbortSignal.timeout(45000) });
  const body = await response.json().catch(() => { throw new Error(`Máy chủ trả phản hồi không hợp lệ (HTTP ${response.status}). Hãy thử lại.`); });
  if (!response.ok) throw new Error(body.error ?? "Không kết nối được máy chủ.");
  return body;
}
export function downloadJson(value: unknown, filename: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
  const anchor = document.createElement("a"); anchor.href = url; anchor.download = filename; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function replayResult(scene: ReplayScene = "muvi") {
  if (scene === "muvi") return jsonApi<PublicDemoResult>("/demo/muvi-replay.json");
  if (scene === "comparison") return jsonApi<PublicDemoResult>("/demo/comparison-replay.json");
  if (scene === "school-color-lab" || scene === "school-hsv" || scene === "school-hsv-adjusted" || scene === "school-opencv-ml") return jsonApi<PublicDemoResult>(`/demo/${scene}-replay.json`);
  if (scene === "school") return jsonApi<PublicDemoResult>("/demo/school-replay.json");
  if (scene === "two-cameras") return jsonApi<PublicDemoResult>("/demo/two-camera-replay.json");
  const root = scene === "campus" ? "/demo/campus-replay/" : "/demo/worker-replay/";
  const result = await jsonApi<PublicDemoResult>(root + "result.json");
  result.cameras = result.cameras.map(camera => ({ ...camera, media_path: root + camera.media_path,
    raw_media_path: camera.raw_media_path ? root + camera.raw_media_path : undefined }));
  return result;
}

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [opsState, setOpsState] = useState<{owner: string; data: OperationsSnapshot}>({owner:"",data:EMPTY_OPERATIONS});
  const [operationsLoading,setOperationsLoading] = useState(false);
  const [access, setAccess] = useState<WorkspaceAccess | null>(null);
  const [data, setData] = useState<WorkspaceSnapshot | null>(null);
  const [jobId, setJobId] = useState("");
  const [job, setJob] = useState<JobView | null>(null);
  const [notes, setNotes] = useState<Review[]>([]);
  const [replay, setReplay] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [online, setOnline] = useState<boolean | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [selection, setSelection] = useState<Selection>(null);
  const loadGeneration = useRef(0);
  const headers = useCallback(() => ({ Authorization: `Bearer ${access?.token ?? ""}`, "Content-Type": "application/json" }), [access]);
  const refresh = useCallback(async () => {
    if (!access) return;
    const snapshot = await jsonApi<WorkspaceSnapshot>(`/api/workspaces/${access.id}`, { headers: headers() });
    setData(snapshot);
  }, [access, headers]);
  const operations = access && opsState.owner === access.id ? opsState.data : EMPTY_OPERATIONS;
  const refreshOperations = useCallback(async () => {
    if (!access) return;
    const data = await jsonApi<OperationsSnapshot>(`/api/workspaces/${access.id}/operations`, { headers: headers() });
    setOpsState({owner:access.id,data});
  },[access,headers]);
  async function operate(body:unknown) {
    if (!access) throw new Error('Tạo hoặc mở không gian làm việc trước khi lưu.');
    const response = await jsonApi<{warning?:string}>(`/api/workspaces/${access.id}/operations`, {method:'POST',headers:headers(),body:JSON.stringify(body)});
    await refreshOperations();
    if(response.warning)setError(response.warning);
  }
  useEffect(() => {
    if(!access)return;
    let cancelled=false; const controller=new AbortController();
    queueMicrotask(()=>{if(!cancelled)setOperationsLoading(true);});
    void jsonApi<OperationsSnapshot>(`/api/workspaces/${access.id}/operations`,{headers:headers(),signal:controller.signal}).then(data=>{if(!cancelled)setOpsState({owner:access.id,data});}).catch(failure=>{if(!cancelled)setError(failure.message);}).finally(()=>{if(!cancelled)setOperationsLoading(false);});
    return ()=>{cancelled=true;controller.abort();};
  },[access,headers]);
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    queueMicrotask(() => {
      if (cancelled) return;
      try {
        const saved = JSON.parse(localStorage.getItem(ACCESS_KEY) ?? "null");
        if (saved && typeof saved.id === "string" && typeof saved.token === "string") setAccess(saved);
        else setLoading(false);
        const requestedReplay = new URLSearchParams(window.location.search).get("demo");
        const explicitReplay = requestedReplay === "muvi" || requestedReplay === "school" || requestedReplay === "two-cameras" || requestedReplay === "school-color-lab" || requestedReplay === "school-hsv" || requestedReplay === "school-hsv-adjusted" || requestedReplay === "school-opencv-ml" ? requestedReplay : null;
        const guest = !explicitReplay && sessionStorage.getItem(GUEST_KEY);
        if (guest) {
          const value = JSON.parse(guest) as WorkspaceAccess;
          void jsonApi<JobView>(`/api/demo/jobs/${value.id}`, { headers: { Authorization: `Bearer ${value.token}` }, signal: controller.signal }).then(current => {
            if (!cancelled && loadGeneration.current === 0 && current.result) { setJob(current); setReplay(true); }
          }).catch(() => {});
        }
        if (explicitReplay) void replayResult(explicitReplay).then(result => {
          if (cancelled || loadGeneration.current !== 0) return;
          setReplay(true); setJob({ id: "sample-replay", status: "completed", stage: "Kết quả mẫu lưu sẵn", progress: 1, worker_online: false, created_at: 0, updated_at: 0, result });
        }).catch(failure => { if (!cancelled) setError(failure.message); });
      } catch { setLoading(false); }
    });
    async function health() {
      try { const state = await jsonApi<{ worker_online: boolean }>("/api/demo/jobs", { signal: controller.signal }); if (!cancelled) setOnline(state.worker_online); }
      catch { if (!cancelled) setOnline(false); }
    }
    void health(); const timer = setInterval(health, 20000);
    return () => { cancelled = true; controller.abort(); clearInterval(timer); };
  }, []);
  useEffect(() => {
    if (!access) return;
    let cancelled = false;
    const controller = new AbortController();
    void jsonApi<WorkspaceSnapshot>(`/api/workspaces/${access.id}`, { headers: headers(), signal: controller.signal })
      .then(snapshot => {
        if (cancelled) return;
        setData(snapshot); setError("");
        const previous = localStorage.getItem(`campus-trace-active-${access.id}`);
        if (previous && snapshot.jobs.some(item => item.id === previous)) setJobId(previous);
        else if (snapshot.jobs[0]) setJobId(snapshot.jobs[0].id);
      }).catch(failure => { if (!cancelled) setError((failure as Error).message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; controller.abort(); };
  }, [access, headers]);
  useEffect(() => {
    if (!access || !jobId || replay) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let cancelled = false;
    const generation = ++loadGeneration.current;
    async function poll() {
      try {
        const current = await jsonApi<JobView & { reviews: Review[] }>(`/api/workspaces/${access!.id}/jobs/${jobId}`, { headers: headers(), signal: controller.signal });
        if (cancelled || generation !== loadGeneration.current) return;
        setJob(current); setNotes(current.reviews); setError("");
        // Renew signed media links while a completed session is open.
        if (current.status !== "failed") timer = setTimeout(poll, ["uploading", "queued", "processing"].includes(current.status) ? 5000 : 25 * 60 * 1000);
      } catch (failure) {
        if (!cancelled) { setError((failure as Error).message); timer = setTimeout(poll, 30000); }
      }
    }
    void poll();
    return () => { cancelled = true; controller.abort(); clearTimeout(timer); };
  }, [access, jobId, replay, headers]);

  async function restore(value: WorkspaceAccess) {
    if (!/^[0-9a-f-]{36}$/.test(value.id) || !/^[A-Za-z0-9_-]{43}$/.test(value.token)) throw new Error("File quyền truy cập không hợp lệ.");
    const snapshot = await jsonApi<WorkspaceSnapshot>(`/api/workspaces/${value.id}`, { headers: { Authorization: `Bearer ${value.token}` } });
    localStorage.setItem(ACCESS_KEY, JSON.stringify(value)); setAccess(value); setData(snapshot);
    sessionStorage.removeItem(GUEST_KEY);
    setReplay(false); setJob(null); setJobId(""); setNotes([]); setSelection(null); setError("");
  }
  async function create(name: string) {
    const value = await jsonApi<WorkspaceAccess>("/api/workspaces", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
    // Persist access immediately: a failed follow-up read must never lose the new workspace.
    localStorage.setItem(ACCESS_KEY, JSON.stringify(value)); setAccess(value); setReplay(false); setJob(null); setJobId(""); setNotes([]); setSelection(null);
    sessionStorage.removeItem(GUEST_KEY);
  }
  async function mutate(body: unknown) {
    if (!access) throw new Error("Tạo hoặc mở không gian riêng trước khi lưu dữ liệu.");
    await jsonApi(`/api/workspaces/${access.id}`, { method: "POST", headers: headers(), body: JSON.stringify(body) });
    await Promise.all([refresh(), refreshOperations()]);
  }
  function selectJob(id: string) {
    if (id === jobId && !replay) return;
    loadGeneration.current++; setJob(null); setNotes([]); setSelection(null); setReplay(false); setJobId(id); setError("");
    sessionStorage.removeItem(GUEST_KEY);
    if (access) localStorage.setItem(`campus-trace-active-${access.id}`, id);
  }
  async function refreshJob() {
    if (!access || !jobId || replay) return;
    const generation = loadGeneration.current;
    const current = await jsonApi<JobView & { reviews: Review[] }>(`/api/workspaces/${access.id}/jobs/${jobId}`, { headers: headers() });
    if (generation === loadGeneration.current) { setJob(current); setNotes(current.reviews); }
  }
  async function attach(value: WorkspaceAccess, name: string, cameraIds: Record<string, string> = {}) {
    await mutate({ action: "attach_job", ...value, name, camera_ids: cameraIds });
    selectJob(value.id);
  }
  async function jobAction(method: "POST" | "DELETE") {
    if (!access || !jobId || replay) return;
    await jsonApi(`/api/workspaces/${access.id}/jobs/${jobId}`, { method, headers: headers() });
    if (method === "DELETE") {
      loadGeneration.current++; setJob(null); setJobId(""); setNotes([]); setSelection(null); await refresh();
    } else await refreshJob();
  }
  async function openGuest(value: WorkspaceAccess) {
    const generation = ++loadGeneration.current;
    const current = await jsonApi<JobView>(`/api/demo/jobs/${value.id}`, { headers: { Authorization: `Bearer ${value.token}` } });
    if (generation !== loadGeneration.current) return;
    if (!current.result) throw new Error("Kết quả chưa sẵn sàng.");
    sessionStorage.setItem(GUEST_KEY, JSON.stringify(value));
    setReplay(true); setJobId(""); setNotes([]); setSelection(null); setJob(current);
  }
  function closeReplay() {
    loadGeneration.current++;
    setReplay(false); setJob(null); setSelection(null); setNotes([]);
    const url = new URL(window.location.href);
    if (url.searchParams.has("demo")) {
      url.searchParams.delete("demo");
      window.history.replaceState(null, "", url);
    }
    setJobId(data?.jobs[0]?.id ?? "");
    const saved = sessionStorage.getItem(GUEST_KEY);
    if (saved && !data?.jobs.length) {
      try {
        void openGuest(JSON.parse(saved) as WorkspaceAccess).catch(failure => setError(failure.message));
      } catch {
        sessionStorage.removeItem(GUEST_KEY);
      }
    }
  }
  async function showReplay(scene: ReplayScene = "muvi") {
    const generation = ++loadGeneration.current;
    const result = await replayResult(scene);
    if (generation !== loadGeneration.current) return;
    loadGeneration.current++; setReplay(true); setJobId(""); setNotes([]); setSelection(null);
    setJob({ id: "sample-replay", status: "completed", stage: "Kết quả mẫu lưu sẵn", progress: 1, worker_online: online === true, created_at: 0, updated_at: 0, result });
  }
  return <Context.Provider value={{ access, data, jobId, job, notes, replay, loading, error, online, selection, searchOpen, setSearchOpen, operations, operationsLoading, refreshOperations, operate,
    setSelection, setError, create, restore, refresh, mutate, selectJob, showReplay, refreshJob, jobAction, attach, openGuest, closeReplay }}>{children}</Context.Provider>;
}
