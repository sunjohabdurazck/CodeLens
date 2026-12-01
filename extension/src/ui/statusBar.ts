import * as vscode from "vscode";

let statusBarItem: vscode.StatusBarItem;

export function initStatusBar(context: vscode.ExtensionContext): vscode.StatusBarItem {
  statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBarItem.command = "codelens.scorePrompt";
  statusBarItem.text = "$(sparkle) CodeLens";
  statusBarItem.show();
  context.subscriptions.push(statusBarItem);
  return statusBarItem;
}

/**
 * BUG FIX: the original used 0-1 thresholds (0.7/0.4) here while scorePanel.ts and the model use a 0-10 scale,
 * so any score >= 0.7 (i.e. almost all of them, e.g. the student's ~2.7) showed "Strong prompt" in the status bar
 * while the panel said "Weak". All display logic now goes through this single function on a 0-1 expected-pass-rate scale.
 * Band cut-offs are PLACEHOLDERS until calibrated on held-out data; the UI says "estimate", never "quality".
 */
export function band(p: number): { icon: string; label: string } {
  if (p >= 0.7) return { icon: "$(check)", label: "Likely to work" };
  if (p >= 0.4) return { icon: "$(warning)", label: "Uncertain" };
  return { icon: "$(error)", label: "Likely to need fixes" };
}

export function showScore(p: number, lo?: number, hi?: number) {
  const { icon, label } = band(p);
  const range = lo !== undefined && hi !== undefined ? ` (${(lo * 100).toFixed(0)}-${(hi * 100).toFixed(0)}%)` : "";
  statusBarItem.text = `${icon} CodeLens: ${(p * 100).toFixed(0)}%${range}`;
  statusBarItem.tooltip = `${label}. Estimated chance generated code passes checks; an estimate, not a guarantee.`;
}
export function showError(message: string) { statusBarItem.text = "$(alert) CodeLens: error"; statusBarItem.tooltip = message; }
export function showLoading() { statusBarItem.text = "$(sync~spin) CodeLens: scoring..."; }
