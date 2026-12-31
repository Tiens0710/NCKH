import "server-only";
import { createHash, createHmac, randomBytes, randomUUID, timingSafeEqual } from "node:crypto";
import { DEMO_SAMPLES } from "./demo-samples";

const BUCKET = "multicam-demo";
const DAILY_IP_LIMIT = 20;
const DAILY_GLOBAL_LIMIT = 30;
export const LIMIT_BYTES = 48 * 1024 * 1024;
type Input = { name: string; size: number; type: string; camera_id: string; path: string; source_path?: string;
  timeline_start_seconds?: number; timeline_known?: boolean; location?: { lat: number; lng: number }; source_kind?: "upload" | "rtsp_capture" };
export type Job = {
  id: string; token_hash: string; status: "uploading" | "queued" | "processing" | "completed" | "failed";
  created_at: number; updated_at: number; stage: string; progress: number;
  asset_status?: "rendering" | "ready" | "failed";
  inputs: Input[]; claim?: string; message?: string;
  sample_id?: string;
};
export class QueueError extends Error { constructor(message: string, public status = 400) { super(message); } }
function config() {
  const url = process.env.SUPABASE_URL, key = process.env.SUPABASE_SECRET_KEY;
  if (!url || !key || !process.env.MULTICAM_WORKER_TOKEN) throw new QueueError("Chưa cấu hình máy chủ tải video.", 503);
  return { url: url.replace(/\/$/, "") + "/storage/v1", key };
}
async function storage(path: string, init: RequestInit = {}) {
  const { url, key } = config();
  try {
    return await fetch(url + path, { ...init, cache: "no-store", signal: AbortSignal.timeout(20000),
      headers: { apikey: key, Authorization: `Bearer ${key}`, "Content-Type": "application/json", ...init.headers } });
  } catch {
    throw new QueueError("Không kết nối được Supabase. Hãy kiểm tra trạng thái dự án hoặc thử lại khi database khởi động xong.", 503);
  }
}
async function checked(response: Response) {
  if (!response.ok) throw new QueueError("Không truy cập được kho lưu trữ. Vui lòng thử lại.", 503);
  return response.json();
}
export async function read<T>(path: string): Promise<T | null> {
  const response = await storage(`/object/authenticated/${BUCKET}/${path}`);
  if (response.status === 404) return null;
  if (response.status === 400) {
    // Storage can wrap a missing-object response in HTTP 400.
    const error = await response.json().catch(() => null);
    if (String(error?.statusCode) === "404" || error?.error === "not_found") return null;
  }
  return checked(response);
}
export async function write(path: string, value: unknown, overwrite = true) {
  const response = await storage(`/object/${BUCKET}/${path}`, { method: "POST",
    headers: { "x-upsert": String(overwrite) }, body: JSON.stringify(value) });
  if (!overwrite && !response.ok) {
    const failure = await response.json().catch(() => ({}));
    if (response.status === 409 || String(failure.statusCode) === "409" || failure.error === "Duplicate") return false;
    throw new QueueError("Không tạo được dữ liệu hàng đợi.", 503);
  }
  await checked(response); return true;
}
export async function listStorageObjects(prefix: string, limit = 100, offset = 0, order: "asc" | "desc" = "asc") {
  return checked(await storage(`/object/list/${BUCKET}`, { method: "POST", body: JSON.stringify({
    prefix, limit, offset, sortBy: { column: "created_at", order },
  }) })) as Promise<{ name: string; metadata?: { size: number } }[]>;
}
const list = (prefix: string) => listStorageObjects(prefix);
async function signed(path: string, upload = false) {
  const data = await checked(await storage(`/object/${upload ? "upload/sign" : "sign"}/${BUCKET}/${path}`, {
    method: "POST", body: JSON.stringify(upload ? {} : { expiresIn: 3600 }),
  }));
  return config().url + (data.url ?? data.signedURL);
}
export async function removeStorageObjects(paths: string[]) {
  if (paths.length) await checked(await storage(`/object/${BUCKET}`, { method: "DELETE", body: JSON.stringify({ prefixes: paths }) }));
}
const remove = removeStorageObjects;
const hash = (value: string) => createHash("sha256").update(value).digest("hex");
function matches(a: string, b: string) {
  return timingSafeEqual(Buffer.from(hash(a)), Buffer.from(hash(b)));
}
export function workerAuth(request: Request) {
  const token = process.env.MULTICAM_WORKER_TOKEN;
  if (!token || !matches(request.headers.get("authorization") ?? "", `Bearer ${token}`)) throw new QueueError("Unauthorized", 401);
}
export async function jobAuth(request: Request, id: string) {
  if (!/^[0-9a-f-]{36}$/.test(id)) throw new QueueError("Không tìm thấy yêu cầu.", 404);
  const job = await read<Job>(`jobs/${id}/state.json`);
  const token = (request.headers.get("authorization") ?? "").replace(/^Bearer /, "");
  if (!job || !matches(hash(token), job.token_hash)) throw new QueueError("Không tìm thấy yêu cầu.", 404);
  if (Date.now() - job.created_at > 86400000) throw new QueueError("Yêu cầu đã hết hạn sau 24 giờ.", 410);
  return job;
}
export async function heartbeat() {
  const state = await read<{ updated_at: number }>("worker.json");
  return !!state && Date.now() - state.updated_at < 45000;
}
export async function createJob(request: Request, body: { files?: { name: string; size: number; type: string;
  camera_name?: string; timeline_start_seconds?: number; location?: { lat: number; lng: number }; source_kind?: string }[]; consent?: boolean }) {
  if (body?.consent !== true || !Array.isArray(body.files) || body.files.length < 2 || body.files.length > 3)
    throw new QueueError("Chọn 2–3 video và đồng ý xử lý dữ liệu.");
  if (!await heartbeat()) throw new QueueError("Kaggle đang ngoại tuyến. Bạn vẫn có thể xem demo có sẵn; hãy thử tải lên khi worker hoạt động.", 503);
  const inputs: Input[] = body.files.map((file, index) => {
    if (!file || typeof file.name !== "string" || !/\.(mp4|mov|avi|mkv|webm)$/i.test(file.name) ||
        !Number.isSafeInteger(file.size) || file.size < 1 || file.size > LIMIT_BYTES)
      throw new QueueError("Mỗi video phải có định dạng hỗ trợ và không quá 48 MB.");
    const extension = file.name.split(".").pop()!.toLowerCase();
    if (file.timeline_start_seconds !== undefined && (typeof file.timeline_start_seconds !== "number" ||
        !Number.isFinite(file.timeline_start_seconds) || file.timeline_start_seconds < 0 || file.timeline_start_seconds > 86400))
      throw new QueueError("Mốc bắt đầu phải từ 0 đến 86400 giây so với cùng một mốc ghi hình.");
    if (file.camera_name !== undefined && (typeof file.camera_name !== "string" || !file.camera_name.trim() || file.camera_name.length > 120))
      throw new QueueError("Tên camera cần có từ 1 đến 120 ký tự.");
    if (file.location !== undefined && (!file.location || typeof file.location.lat !== "number" || typeof file.location.lng !== "number" ||
        !Number.isFinite(file.location.lat) || !Number.isFinite(file.location.lng) || Math.abs(file.location.lat) > 90 || Math.abs(file.location.lng) > 180))
      throw new QueueError("Tọa độ camera không hợp lệ.");
    if (file.source_kind !== undefined && !["upload", "rtsp_capture"].includes(file.source_kind))
      throw new QueueError("Nguồn camera không hợp lệ.");
    return { name: file.name.slice(0, 120), size: file.size, type: "application/octet-stream",
      camera_id: `CAM-${index + 1}`, path: `inputs/CAM-${index + 1}.${extension}`,
      ...(file.camera_name ? { name: file.camera_name.trim() } : {}),
      timeline_start_seconds: file.timeline_start_seconds ?? 0, timeline_known: file.timeline_start_seconds !== undefined,
      ...(file.location ? { location: { lat: file.location.lat, lng: file.location.lng } } : {}),
      source_kind: file.source_kind === "rtsp_capture" ? "rtsp_capture" : "upload" };
  });
  return allocateJob(request, inputs);
}
async function allocateJob(request: Request, inputs: Input[], sampleId?: string) {
  // Durable atomic quotas; raising the limit preserves slots already used today.
  const day = new Date().toISOString().slice(0, 10);
  const ip = request.headers.get("x-vercel-forwarded-for") ?? request.headers.get("x-forwarded-for") ?? "unknown";
  const digest = createHmac("sha256", process.env.MULTICAM_WORKER_TOKEN!).update(ip).digest("hex");
  for (const [scope, limit] of [[digest, DAILY_IP_LIMIT], ["global", DAILY_GLOBAL_LIMIT]] as const) {
    let reserved = false;
    for (let index = 0; index < limit; index++) {
      if (await write(`quota/${day}/${scope}/${index}.json`, { at: Date.now() }, false)) { reserved = true; break; }
    }
    if (!reserved) throw new QueueError(scope === "global"
      ? `Toàn bộ demo đã đạt giới hạn ${DAILY_GLOBAL_LIMIT} lượt hôm nay. Giới hạn đặt lại lúc 07:00 (giờ Việt Nam).`
      : `IP của bạn đã đạt giới hạn ${DAILY_IP_LIMIT} lượt hôm nay. Giới hạn đặt lại lúc 07:00 (giờ Việt Nam).`, 429);
  }
  const id = randomUUID(), token = randomBytes(32).toString("base64url");
  const job: Job = { id, token_hash: hash(token), status: "uploading", created_at: Date.now(),
    updated_at: Date.now(), inputs, stage: "Đang tải video", progress: 0 };
  if (sampleId) {
    job.sample_id = sampleId; job.status = "queued"; job.stage = "Đang chờ Kaggle xử lý video mẫu";
    await write(`jobs/${id}/state.json`, job, false);
    await write(`pending/${id}.json`, { id });
    return { id, token, uploads: [] };
  }
  await write(`jobs/${id}/state.json`, job, false);
  const uploads = await Promise.all(inputs.map(async (input) => ({ ...input, url: await signed(`jobs/${id}/${input.path}`, true) })));
  return { id, token, uploads };
}
export async function createSampleJob(request: Request, sampleId: unknown) {
  const sample = DEMO_SAMPLES.find(item => item.id === sampleId);
  if (!sample) throw new QueueError("Bộ video mẫu không hợp lệ.");
  // Research-only distribution must not silently become a public anonymous service.
  // Enable only after authenticated research access or public replay permission is resolved.
  if (sample.research_only) throw new QueueError("Bộ này dành cho nghiên cứu riêng tư; chưa mở quyền phát lại công khai.", 403);
  if (!await heartbeat()) throw new QueueError("Kaggle đang ngoại tuyến. Hãy bật worker trước khi chạy AI.", 503);
  const prefixes = [...new Set(sample.cameras.map(camera => `${sample.storage_prefix}/${camera.file}`.split("/").slice(0, -1).join("/")))];
  const entries = await Promise.all(prefixes.map(async prefix => ({ prefix, objects: await list(prefix) })));
  if (!sample.cameras.every(camera => entries.some(entry => entry.objects.some(object =>
      `${entry.prefix}/${object.name}` === `${sample.storage_prefix}/${camera.file}` && object.metadata?.size === camera.size))))
    throw new QueueError("Bộ video đầu vào chưa sẵn sàng trên máy chủ.", 503);
  return allocateJob(request, sample.cameras.map((camera, index) => ({
    name: camera.name, size: camera.size, type: "video/mp4", camera_id: `CAM-${index + 1}`,
    path: `inputs/CAM-${index + 1}.mp4`, source_path: `${sample.storage_prefix}/${camera.file}`,
    timeline_start_seconds: camera.timeline_start_seconds ?? (sample.simulation ? index * 30 : 0),
    timeline_known: camera.timeline_start_seconds !== undefined || sample.simulation,
  })), sample.id);
}
export async function submit(job: Job) {
  const current = await read<Job>(`jobs/${job.id}/state.json`);
  if (!current) throw new QueueError("Không tìm thấy yêu cầu.", 404);
  job = current;
  if (job.status === "queued") {
    if (Date.now() - job.created_at <= 86400000)
      await write(`pending/${job.id}.json`, { id: job.id }, false);
    return { status: job.status };
  }
  if (job.status !== "uploading") return { status: job.status };
  if (Date.now() - job.created_at > 3600000) throw new QueueError("Phiên tải lên đã hết hạn.", 410);
  const objects = await list(`jobs/${job.id}/inputs`);
  if (!job.inputs.every(input => objects.some(object => object.name === input.path.split("/").pop() &&
      object.metadata?.size === input.size))) throw new QueueError("Video chưa được tải lên đầy đủ.");
  const latest = await read<Job>(`jobs/${job.id}/state.json`);
  if (!latest) throw new QueueError("Không tìm thấy yêu cầu.", 404);
  if (latest.status !== "uploading") {
    if (latest.status === "queued") await write(`pending/${job.id}.json`, { id: job.id }, false);
    return { status: latest.status };
  }
  job.status = "queued"; job.stage = "Đang chờ Kaggle"; job.updated_at = Date.now();
  await write(`jobs/${job.id}/state.json`, job);
  await write(`pending/${job.id}.json`, { id: job.id }, false);
  return { status: job.status };
}
export async function resumeUploadTargets(job: Job) {
  if (job.status !== "uploading" || Date.now() - job.created_at > 3600000) throw new QueueError("Phiên tải không còn mở. Hãy tạo phiên mới.", 409);
  return Promise.all(job.inputs.map(async input => ({ camera_id: input.camera_id, name: input.name, size: input.size,
    url: await signed(`jobs/${job.id}/${input.path}`, true) })));
}
export async function deleteJob(job: Job) {
  if (job.status === "processing" && Date.now() - job.updated_at < 120000)
    throw new QueueError("Đợi AI xử lý xong trước khi xóa.", 409);
  if (job.asset_status === "rendering" && Date.now() - job.updated_at < 600000)
    throw new QueueError("Kết quả đã sẵn sàng; đợi video có khung bao được dựng xong rồi hãy xóa.", 409);
  const paths = [`pending/${job.id}.json`, `claims/${job.id}.json`];
  for (const folder of ["inputs", "outputs"]) {
    for (const object of await list(`jobs/${job.id}/${folder}`)) paths.push(`jobs/${job.id}/${folder}/${object.name}`);
  }
  paths.push(`jobs/${job.id}/state.json`);
  await remove(paths); return { ok: true };
}
export async function view(job: Job) {
  const online = await heartbeat();
  const stalled = job.status === "processing" && Date.now() - job.updated_at > 120000;
  const abandoned = job.status === "processing" && Date.now() - job.updated_at > 720000;
  const expired = job.status === "uploading" && Date.now() - job.created_at > 3600000 || job.status === "queued" && Date.now() - job.created_at > 86400000;
  let result = null;
  if (job.status === "completed") {
    result = await read<Record<string, unknown>>(`jobs/${job.id}/outputs/result.json`);
    if (result) {
      const sample = DEMO_SAMPLES.find(item => item.id === job.sample_id);
      if (sample) result.source = { name: sample.source_name, url: sample.source_url, license: sample.license,
        license_url: sample.license_url, attribution: sample.attribution,
        changes: `${sample.changes ?? ""} Output adds estimated bounding boxes, temporary track IDs and clothing-color labels; no biometric identity verification.` };
    }
    if (result && Array.isArray(result.cameras)) result.cameras = await Promise.all(result.cameras.map(async camera => {
      const raw = camera.raw_media_path === `${camera.camera_id}-raw.mp4`
        ? await signed(`jobs/${job.id}/outputs/${camera.camera_id}-raw.mp4`) : undefined;
      const media = raw && (job.asset_status === "rendering" || job.asset_status === "failed")
        ? raw : await signed(`jobs/${job.id}/outputs/${camera.camera_id}.mp4`);
      return {
        ...camera, media_path: media,
        // Authoritative metadata comes from the submitted job, never a guessed campus position.
        ...cameraMetadata(job, camera.camera_id),
        raw_media_path: raw,
      };
    }));
  }
  const assetStatus = job.asset_status === "rendering" && Date.now() - job.updated_at > 600000
    ? "failed" : job.asset_status;
  return { id: job.id, sample_id: job.sample_id, created_at: job.created_at, updated_at: job.updated_at,
    status: abandoned || expired ? "failed" : job.status,
    stage: abandoned ? "Lượt xử lý đã gián đoạn" : stalled ? "Đang chờ worker cập nhật" : expired ? "Phiên chờ đã hết hạn" :
      assetStatus === "failed" && job.asset_status === "rendering" ? "Kết quả đã sẵn sàng; video tải về chưa dựng được" : job.stage,
    asset_status: assetStatus,
    progress: job.progress, message: abandoned ? "Worker chưa gửi tiến độ trong 12 phút. Hãy bật worker rồi bấm Chạy AI để gửi lượt mới." : stalled ? "Chưa có tiến độ mới trong 2 phút. Trang vẫn đang theo dõi lượt chạy." : expired ? "Phiên tải quá 1 giờ hoặc chờ xử lý quá 24 giờ. Hãy xóa phiên này và gửi video trong phiên mới." : job.message,
    worker_online: online, result };
}
export async function workerAction(body: Record<string, unknown>) {
  await write("worker.json", { updated_at: Date.now() });
  if (body.action === "claim") {
    for (const entry of await list("pending")) {
      const id = entry.name.replace(/\.json$/, "");
      if (!/^[0-9a-f-]{36}$/.test(id)) continue;
      const job = await read<Job>(`jobs/${id}/state.json`);
      if (!job || job.status !== "queued" || Date.now() - job.created_at > 86400000) {
        await remove([`pending/${id}.json`]); continue;
      }
      // Prepare every URL before committing the claim. Failed signing must leave the job queued.
      const inputs = await Promise.all(job.inputs.map(async input => ({ ...input, url: await signed(input.source_path ?? `jobs/${id}/${input.path}`) })));
      const outputs = await Promise.all([...inputs.flatMap(input => [`${input.camera_id}.mp4`, `${input.camera_id}-raw.mp4`]), "overview.jpg", "result.json"].map(async name => ({
        name, url: await signed(`jobs/${id}/outputs/${name}`, true),
      })));
      const claim = randomUUID();
      const claimPath = `claims/${id}.json`;
      try {
        if (!await write(claimPath, { claim }, false)) continue;
      } catch (error) {
        const reserved = await read<{ claim: string }>(claimPath);
        if (reserved?.claim !== claim) throw error;
      }
      try {
        const current = await read<Job>(`jobs/${id}/state.json`);
        if (!current || current.status !== "queued" || Date.now() - current.created_at > 86400000) {
          await remove([`claims/${id}.json`, `pending/${id}.json`]);
          continue;
        }
        await write(`jobs/${id}/state.json`, { ...current, claim, status: "processing", stage: "Kaggle đã nhận video", updated_at: Date.now() });
      } catch (error) {
        const current = await read<Job>(`jobs/${id}/state.json`);
        if (current?.status !== "processing" || current.claim !== claim) {
          await remove([`claims/${id}.json`]);
          throw error;
        }
        // The write committed even though its response was lost.
      }
      // A leftover pending marker is harmless; the next poll removes it.
      await remove([`pending/${id}.json`]).catch(() => {});
      const sample = DEMO_SAMPLES.find(item => item.id === job.sample_id);
      return { job: { id, claim, inputs, outputs, simulation: sample?.simulation ?? false,
        provenance: sample ? `${sample.source_name}: ${sample.title}; ${sample.duration_seconds}s raw clips` : "User-provided camera recordings; capture metadata supplied by operator",
        source: sample ? { name: sample.source_name, url: sample.source_url, license: sample.license,
          license_url: sample.license_url, attribution: sample.attribution, changes: sample.changes }
          : { name: "Video khách tải lên", url: "" } } };
    }
    return { job: null };
  }
  if (body.action === "heartbeat") return { ok: true };
  const id = String(body.id ?? "");
  if (!/^[0-9a-f-]{36}$/.test(id)) throw new QueueError("Invalid job");
  const job = await read<Job>(`jobs/${id}/state.json`);
  const claimMatches = !!job && matches(String(body.claim ?? ""), job.claim ?? "");
  if ((body.action === "complete" || body.action === "fail") && job?.status === "completed" && claimMatches)
    return { ok: true, asset_status: job.asset_status };
  if (body.action === "assets_ready" || body.action === "assets_failed") {
    const alreadyApplied = body.action === "assets_ready" ? "ready" : "failed";
    if (job?.status === "completed" && claimMatches && job.asset_status === alreadyApplied)
      return { ok: true, asset_status: job.asset_status };
    if (!job || job.status !== "completed" || !claimMatches || job.asset_status !== "rendering")
      throw new QueueError("Invalid asset update", 409);
    job.asset_status = body.action === "assets_ready" ? "ready" : "failed";
    job.stage = body.action === "assets_ready" ? "Đã xử lý xong" : "Kết quả đã sẵn sàng; video tải về chưa dựng được";
    job.updated_at = Date.now();
    await write(`jobs/${id}/state.json`, job);
    return { ok: true };
  }
  if (!job || job.status !== "processing" || !claimMatches) throw new QueueError("Invalid claim", 409);
  if (body.action === "complete") {
    const result = body.result_uploaded === true
      ? await read<Record<string, unknown>>(`jobs/${id}/outputs/result.json`)
      : body.result as Record<string, unknown>;
    if (!result || !Array.isArray(result.cameras) || result.cameras.length !== job.inputs.length ||
        new Set(result.cameras.map(camera => camera?.camera_id)).size !== job.inputs.length ||
        result.cameras.some(camera => !job.inputs.some(input => input.camera_id === camera?.camera_id)))
      throw new QueueError("Invalid result");
    const objects = await list(`jobs/${id}/outputs`);
    if (!job.inputs.every(input => objects.some(object => object.name === `${input.camera_id}-raw.mp4` && (object.metadata?.size ?? 0) > 0)))
      throw new QueueError("Missing raw result videos");
    if (body.result_uploaded !== true) {
      result.cameras = result.cameras.map((camera: { camera_id: string }) => ({ ...camera, ...cameraMetadata(job, camera.camera_id) }));
      await write(`jobs/${id}/outputs/result.json`, result);
    }
    job.status = "completed"; job.progress = 1; job.asset_status = "rendering";
    job.stage = "Kết quả đã sẵn sàng · đang dựng video có khung bao";
  } else if (body.action === "fail") {
    job.status = "failed"; job.stage = "Xử lý không thành công";
    job.message = String(body.message ?? "Worker failed").slice(0, 300);
  } else if (body.action === "progress") {
    job.progress = Math.max(0, Math.min(0.99, Number(body.progress) || 0));
    job.stage = String(body.stage ?? "Đang xử lý").slice(0, 120);
  } else throw new QueueError("Invalid action");
  job.updated_at = Date.now(); await write(`jobs/${id}/state.json`, job);
  return { ok: true };
}
function cameraMetadata(job: Job, cameraId: string) {
  const input = job.inputs.find(item => item.camera_id === cameraId);
  if (!input) return {};
  return { timeline_known: input.timeline_known ?? !!job.sample_id,
    timeline_start_seconds: input.timeline_start_seconds ?? 0,
    location: input.location,
    ...(input.source_kind ? { source_kind: input.source_kind } : {}) };
}
export async function jsonBody(request: Request) {
  const text = await request.text();
  if (text.length > 2500000) throw new QueueError("Request too large", 413);
  let body;
  try { body = JSON.parse(text); } catch { throw new QueueError("Invalid JSON"); }
  if (!body || typeof body !== "object" || Array.isArray(body)) throw new QueueError("Invalid JSON");
  return body;
}
export function failure(error: unknown) {
  return Response.json({ error: error instanceof QueueError ? error.message : "Máy chủ gặp lỗi. Vui lòng thử lại." },
    { status: error instanceof QueueError ? error.status : 500, headers: { "Cache-Control": "no-store" } });
}
