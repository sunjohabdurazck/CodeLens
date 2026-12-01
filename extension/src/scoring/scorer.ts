import axios from "axios";
import * as vscode from "vscode";

export interface ScoreResult { pass_rate: number; lo?: number; hi?: number; model_version: string; }

export function serverUrl(): string {
  return vscode.workspace.getConfiguration("codelens").get<string>("serverUrl", "http://127.0.0.1:8000/score");
}
export async function scorePrompt(prompt: string, timeoutMs = 5000): Promise<ScoreResult> {
  const r = await axios.post<ScoreResult>(serverUrl(), { prompt }, { timeout: timeoutMs });
  return r.data;
}
