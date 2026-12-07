import { execFile } from "child_process";
import fs from "fs/promises";
import os from "os";
import path from "path";
import { promisify } from "util";

const execFileAsync = promisify(execFile);

export interface LocalLlmChatOptions {
  systemPrompt?: string;
  userPrompt: string;
  imagesBase64?: string[];
  jsonSchema?: Record<string, unknown>;
  maxTokens?: number;
  temperature?: number;
  timeoutMs?: number;
  failFastIfBusy?: boolean;
}

export function getLocalLlmCandidates(): string[] {
  const configured = (process.env.LOCAL_LLM_URL || "").trim().replace(/\/+$/, "");
  return Array.from(
    new Set([
      ...(configured ? [configured] : []),
      "http://llm-hub:8095",
      "http://100.126.14.87:8095",
    ])
  );
}

export function hasLocalMacMiniLlm(): boolean {
  return (process.env.LOCAL_LLM_API_KEY || "").trim().length > 0;
}

/**
 * Konverterer de første sider af en scannet PDF til JPEG-billeder (base64) via poppler `pdftoppm`,
 * så lokal Gemma 4 Vision på Mac Mini kan læse indscannede dokumenter og plantegninger.
 */
export async function renderPdfPagesToJpegBase64(
  pdfBuffer: Buffer,
  maxPages = 2
): Promise<string[]> {
  if (!pdfBuffer || pdfBuffer.length < 50) return [];
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "maegler-pdf-"));
  const inPdf = path.join(tmpDir, "input.pdf");
  const outPrefix = path.join(tmpDir, "page");
  try {
    await fs.writeFile(inPdf, pdfBuffer);
    await execFileAsync(
      "pdftoppm",
      [
        "-jpeg",
        "-jpegopt",
        "quality=78",
        "-scale-to",
        "1152",
        "-f",
        "1",
        "-l",
        String(Math.max(1, maxPages)),
        inPdf,
        outPrefix,
      ],
      { timeout: 10000 }
    );
    const entries = (await fs.readdir(tmpDir))
      .filter((f) => f.startsWith("page") && f.endsWith(".jpg"))
      .sort();
    const out: string[] = [];
    for (const fn of entries.slice(0, maxPages)) {
      const buf = await fs.readFile(path.join(tmpDir, fn));
      if (buf.length > 100) {
        out.push(buf.toString("base64"));
      }
    }
    return out;
  } catch {
    return [];
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Kalder den lokale Mac Mini MLX GPU-hub (gemma4:12b på http://llm-hub:8095 / Tailscale).
 * Koster 0,00 kr. og tæller IKKE mod det daglige Google Gemini-budgetloft.
 */
export async function callLocalMacMiniLlm(opts: LocalLlmChatOptions): Promise<string> {
  const apiKey = (process.env.LOCAL_LLM_API_KEY || "").trim();
  if (!apiKey) {
    throw new Error("LOCAL_LLM_API_KEY er ikke sat");
  }
  const model = (process.env.LOCAL_LLM_MODEL || "gemma4:12b").trim();
  const timeoutMs = opts.timeoutMs ?? 35000;

  const messages: Array<Record<string, unknown>> = [];
  if (opts.systemPrompt) {
    messages.push({ role: "system", content: opts.systemPrompt });
  }
  const userMsg: Record<string, unknown> = {
    role: "user",
    content: opts.userPrompt,
  };
  if (opts.imagesBase64 && opts.imagesBase64.length > 0) {
    userMsg.images = opts.imagesBase64;
  }
  messages.push(userMsg);

  const payload: Record<string, unknown> = {
    model,
    stream: false,
    think: false,
    keep_alive: "5m",
    messages,
    options: {
      temperature: opts.temperature ?? 0.1,
      num_ctx: 8192,
      num_predict: opts.maxTokens ?? 1500,
      num_thread: 10,
    },
  };
  if (opts.jsonSchema) {
    payload.format = opts.jsonSchema;
  }

  let lastErr = "Kunne ikke nå lokal Mac Mini AI";
  for (const baseUrl of getLocalLlmCandidates()) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(`${baseUrl}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          Authorization: `Bearer ${apiKey}`,
          ...(opts.failFastIfBusy ? { "X-Fail-Fast-If-Busy": "true" } : {}),
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (!resp.ok) {
        const errText = await resp.text().catch(() => "");
        lastErr = `HTTP ${resp.status}: ${errText.slice(0, 180)}`;
        if (resp.status === 503 && opts.failFastIfBusy) {
          throw new Error(lastErr);
        }
        continue;
      }
      const data = (await resp.json()) as { message?: { content?: string } };
      const content = data?.message?.content;
      if (typeof content === "string" && content.trim().length > 0) {
        return content.trim();
      }
      lastErr = "Tomt svar fra lokal Mac Mini AI";
    } catch (err) {
      clearTimeout(timer);
      lastErr = err instanceof Error ? err.message : "Netværksfejl mod lokal Mac Mini AI";
      if (opts.failFastIfBusy && lastErr.includes("503")) {
        break;
      }
    }
  }
  throw new Error(lastErr);
}
