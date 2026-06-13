/**
 * Subagent Tool - Delegate tasks to specialized agents
 *
 * Spawns a separate `pi` process for each subagent invocation,
 * giving it an isolated context window.
 *
 * Supports three modes:
 *   - Single: { agent: "name", task: "..." }
 *   - Parallel: { tasks: [{ agent: "name", task: "..." }, ...] }
 *   - Chain: { chain: [{ agent: "name", task: "... {previous} ..." }, ...] }
 *
 * Uses JSON mode to capture structured output from subagents.
 */

import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentEvent, AgentToolResult } from "@earendil-works/pi-agent-core";
import type { Message, ModelThinkingLevel } from "@earendil-works/pi-ai";
import { StringEnum } from "@earendil-works/pi-ai";
import type { ExtensionAPI, SessionInfo } from "@earendil-works/pi-coding-agent";
import { getMarkdownTheme, RpcClient, SessionManager, withFileMutationQueue } from "@earendil-works/pi-coding-agent";
import { Container, Markdown, Spacer, Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { type AgentConfig, type AgentScope, discoverAgents } from "./agents.ts";

const MAX_PARALLEL_TASKS = 8;
const MAX_CONCURRENCY = 4;
const COLLAPSED_ITEM_COUNT = 10;
const PER_TASK_OUTPUT_CAP = 50 * 1024;

function formatTokens(count: number): string {
	if (count < 1000) return count.toString();
	if (count < 10000) return `${(count / 1000).toFixed(1)}k`;
	if (count < 1000000) return `${Math.round(count / 1000)}k`;
	return `${(count / 1000000).toFixed(1)}M`;
}

function formatUsageStats(
	usage: {
		input: number;
		output: number;
		cacheRead: number;
		cacheWrite: number;
		cost: number;
		contextTokens?: number;
		turns?: number;
	},
	model?: string,
): string {
	const parts: string[] = [];
	if (usage.turns) parts.push(`${usage.turns} turn${usage.turns > 1 ? "s" : ""}`);
	if (usage.input) parts.push(`↑${formatTokens(usage.input)}`);
	if (usage.output) parts.push(`↓${formatTokens(usage.output)}`);
	if (usage.cacheRead) parts.push(`R${formatTokens(usage.cacheRead)}`);
	if (usage.cacheWrite) parts.push(`W${formatTokens(usage.cacheWrite)}`);
	if (usage.cost) parts.push(`$${usage.cost.toFixed(4)}`);
	if (usage.contextTokens && usage.contextTokens > 0) {
		parts.push(`ctx:${formatTokens(usage.contextTokens)}`);
	}
	if (model) parts.push(model);
	return parts.join(" ");
}

function formatToolCall(
	toolName: string,
	args: Record<string, unknown>,
	themeFg: (color: any, text: string) => string,
): string {
	const shortenPath = (p: string) => {
		const home = os.homedir();
		return p.startsWith(home) ? `~${p.slice(home.length)}` : p;
	};

	switch (toolName) {
		case "bash": {
			const command = (args.command as string) || "...";
			const preview = command.length > 60 ? `${command.slice(0, 60)}...` : command;
			return themeFg("muted", "$ ") + themeFg("toolOutput", preview);
		}
		case "read": {
			const rawPath = (args.file_path || args.path || "...") as string;
			const filePath = shortenPath(rawPath);
			const offset = args.offset as number | undefined;
			const limit = args.limit as number | undefined;
			let text = themeFg("accent", filePath);
			if (offset !== undefined || limit !== undefined) {
				const startLine = offset ?? 1;
				const endLine = limit !== undefined ? startLine + limit - 1 : "";
				text += themeFg("warning", `:${startLine}${endLine ? `-${endLine}` : ""}`);
			}
			return themeFg("muted", "read ") + text;
		}
		case "write": {
			const rawPath = (args.file_path || args.path || "...") as string;
			const filePath = shortenPath(rawPath);
			const content = (args.content || "") as string;
			const lines = content.split("\n").length;
			let text = themeFg("muted", "write ") + themeFg("accent", filePath);
			if (lines > 1) text += themeFg("dim", ` (${lines} lines)`);
			return text;
		}
		case "edit": {
			const rawPath = (args.file_path || args.path || "...") as string;
			return themeFg("muted", "edit ") + themeFg("accent", shortenPath(rawPath));
		}
		case "ls": {
			const rawPath = (args.path || ".") as string;
			return themeFg("muted", "ls ") + themeFg("accent", shortenPath(rawPath));
		}
		case "find": {
			const pattern = (args.pattern || "*") as string;
			const rawPath = (args.path || ".") as string;
			return themeFg("muted", "find ") + themeFg("accent", pattern) + themeFg("dim", ` in ${shortenPath(rawPath)}`);
		}
		case "grep": {
			const pattern = (args.pattern || "") as string;
			const rawPath = (args.path || ".") as string;
			return (
				themeFg("muted", "grep ") +
				themeFg("accent", `/${pattern}/`) +
				themeFg("dim", ` in ${shortenPath(rawPath)}`)
			);
		}
		default: {
			const argsStr = JSON.stringify(args);
			const preview = argsStr.length > 50 ? `${argsStr.slice(0, 50)}...` : argsStr;
			return themeFg("accent", toolName) + themeFg("dim", ` ${preview}`);
		}
	}
}

interface UsageStats {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	cost: number;
	contextTokens: number;
	turns: number;
}

interface SingleResult {
	agent: string;
	agentSource: "package" | "user" | "project" | "unknown";
	task: string;
	taskSummary?: string;
	exitCode: number;
	messages: Message[];
	stderr: string;
	usage: UsageStats;
	model?: string;
	stopReason?: string;
	errorMessage?: string;
	step?: number;
	sessionId?: string;
	sessionFile?: string;
	sessionName?: string;
}

interface SubagentDetails {
	mode: "single" | "parallel" | "chain";
	agentScope: AgentScope;
	projectAgentsDir: string | null;
	results: SingleResult[];
	backgroundStatus?: BackgroundTaskStatus;
	startedAt?: string;
	completedAt?: string;
}

type BackgroundTaskStatus = "running" | "completed" | "failed";
type BackgroundNotifyMode = "final" | "each";

type BackgroundTaskState = {
	taskId: string;
	mode: "single" | "parallel" | "chain";
	runKind: "background" | "foreground";
	status: BackgroundTaskStatus;
	startedAt: string;
	completedAt?: string;
	agentScope: AgentScope;
	projectAgentsDir: string | null;
	results: SingleResult[];
};

function getFinalOutput(messages: Message[]): string {
	for (let i = messages.length - 1; i >= 0; i--) {
		const msg = messages[i];
		if (msg.role === "assistant") {
			for (const part of msg.content) {
				if (part.type === "text") return part.text;
			}
		}
	}
	return "";
}

function isFailedResult(result: SingleResult): boolean {
	if (result.stopReason === "error" || result.stopReason === "aborted") return true;
	if (result.stopReason === "stop") return false;
	return result.exitCode !== 0;
}

function getResultOutput(result: SingleResult): string {
	if (isFailedResult(result)) {
		return result.errorMessage || result.stderr || getFinalOutput(result.messages) || "(no output)";
	}
	return getFinalOutput(result.messages) || "(no output)";
}

function truncateParallelOutput(output: string): string {
	const byteLength = Buffer.byteLength(output, "utf8");
	if (byteLength <= PER_TASK_OUTPUT_CAP) return output;

	let truncated = output.slice(0, PER_TASK_OUTPUT_CAP);
	while (Buffer.byteLength(truncated, "utf8") > PER_TASK_OUTPUT_CAP) {
		truncated = truncated.slice(0, -1);
	}
	return `${truncated}\n\n[Output truncated: ${byteLength - Buffer.byteLength(truncated, "utf8")} bytes omitted. Full output preserved in tool details.]`;
}

function formatSessionFooter(result: SingleResult): string {
	if (!result.sessionId) return "";
	const lines = ["", `Session ID: ${result.sessionId}`];
	if (result.sessionName) lines.push(`Session Name: ${result.sessionName}`);
	if (result.sessionFile) lines.push(`Session File: ${result.sessionFile}`);
	return `\n\n${lines.join("\n")}`;
}

function summarizeMessages(messages: Message[]): {
	usage: UsageStats;
	model?: string;
	stopReason?: string;
	errorMessage?: string;
} {
	const usage: UsageStats = {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		cost: 0,
		contextTokens: 0,
		turns: 0,
	};
	let model: string | undefined;
	let stopReason: string | undefined;
	let errorMessage: string | undefined;
	for (const msg of messages) {
		if (msg.role !== "assistant") continue;
		usage.turns++;
		const stats = msg.usage;
		if (stats) {
			usage.input += stats.input || 0;
			usage.output += stats.output || 0;
			usage.cacheRead += stats.cacheRead || 0;
			usage.cacheWrite += stats.cacheWrite || 0;
			usage.cost += stats.cost?.total || 0;
			usage.contextTokens = stats.totalTokens || usage.contextTokens;
		}
		if (!model && msg.model) model = msg.model;
		if (msg.stopReason) stopReason = msg.stopReason;
		if (msg.errorMessage) errorMessage = msg.errorMessage;
	}
	return { usage, model, stopReason, errorMessage };
}

type DisplayItem = { type: "text"; text: string } | { type: "toolCall"; name: string; args: Record<string, any> };

function getDisplayItems(messages: Message[]): DisplayItem[] {
	const items: DisplayItem[] = [];
	for (const msg of messages) {
		if (msg.role === "assistant") {
			for (const part of msg.content) {
				if (part.type === "text") items.push({ type: "text", text: part.text });
				else if (part.type === "toolCall") items.push({ type: "toolCall", name: part.name, args: part.arguments });
			}
		}
	}
	return items;
}

async function mapWithConcurrencyLimit<TIn, TOut>(
	items: TIn[],
	concurrency: number,
	fn: (item: TIn, index: number) => Promise<TOut>,
): Promise<TOut[]> {
	if (items.length === 0) return [];
	const limit = Math.max(1, Math.min(concurrency, items.length));
	const results: TOut[] = new Array(items.length);
	let nextIndex = 0;
	const workers = new Array(limit).fill(null).map(async () => {
		while (true) {
			const current = nextIndex++;
			if (current >= items.length) return;
			results[current] = await fn(items[current], current);
		}
	});
	await Promise.all(workers);
	return results;
}

async function writePromptToTempFile(agentName: string, prompt: string): Promise<{ dir: string; filePath: string }> {
	const tmpDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), "pi-subagent-"));
	const safeName = agentName.replace(/[^\w.-]+/g, "_");
	const filePath = path.join(tmpDir, `prompt-${safeName}.md`);
	await withFileMutationQueue(filePath, async () => {
		await fs.promises.writeFile(filePath, prompt, { encoding: "utf-8", mode: 0o600 });
	});
	return { dir: tmpDir, filePath };
}

function getPiInvocation(args: string[]): { command: string; args: string[] } {
	const currentScript = process.argv[1];
	const isBunVirtualScript = currentScript?.startsWith("/$bunfs/root/");
	if (currentScript && !isBunVirtualScript && fs.existsSync(currentScript)) {
		return { command: process.execPath, args: [currentScript, ...args] };
	}

	const execName = path.basename(process.execPath).toLowerCase();
	const isGenericRuntime = /^(node|bun)(\.exe)?$/.test(execName);
	if (!isGenericRuntime) {
		return { command: process.execPath, args };
	}

	return { command: "pi", args };
}

const BACKGROUND_ENTRY = "subagent-background-task";
const BACKGROUND_NOTIFICATION_ENTRY = "subagent-background-notification";
const BACKGROUND_DEBUG_ENTRY = "subagent-background-debug";
const SUBAGENT_CONFIG_PATH = path.join(os.homedir(), ".pi", "config", "subagent-lingye.json");

function createEmptyUsage(): UsageStats {
	return { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 };
}

function toBackgroundState(
	taskId: string,
	mode: "single" | "parallel" | "chain",
	runKind: "background" | "foreground",
	agentScope: AgentScope,
	projectAgentsDir: string | null,
	results: SingleResult[],
	status: BackgroundTaskStatus,
	startedAt?: string,
): BackgroundTaskState {
	return {
		taskId,
		mode,
		runKind,
		status,
		startedAt: startedAt ?? new Date().toISOString(),
		completedAt: status === "running" ? undefined : new Date().toISOString(),
		agentScope,
		projectAgentsDir,
		results,
	};
}

function normalizeTaskState(data: unknown): BackgroundTaskState | undefined {
	if (!data || typeof data !== "object") return undefined;
	const record = data as Record<string, unknown>;
	if (Array.isArray(record.results)) {
		return {
			taskId: typeof record.taskId === "string" ? record.taskId : `legacy-${randomUUID()}`,
			mode:
				record.mode === "parallel" || record.mode === "chain" || record.mode === "single" ? record.mode : "single",
			runKind: record.runKind === "foreground" ? "foreground" : "background",
			status:
				record.status === "completed" || record.status === "failed" || record.status === "running"
					? record.status
					: "completed",
			startedAt: typeof record.startedAt === "string" ? record.startedAt : new Date().toISOString(),
			completedAt: typeof record.completedAt === "string" ? record.completedAt : undefined,
			agentScope:
				record.agentScope === "project" || record.agentScope === "both" || record.agentScope === "user"
					? record.agentScope
					: "user",
			projectAgentsDir: typeof record.projectAgentsDir === "string" ? record.projectAgentsDir : null,
			results: record.results as SingleResult[],
		};
	}
	if (record.result && typeof record.result === "object") {
		const singleResult = record.result as SingleResult;
		return {
			taskId: singleResult.sessionId ?? `legacy-${randomUUID()}`,
			mode: "single",
			runKind: "background",
			status:
				record.status === "completed" || record.status === "failed" || record.status === "running"
					? record.status
					: "completed",
			startedAt: typeof record.startedAt === "string" ? record.startedAt : new Date().toISOString(),
			completedAt: typeof record.completedAt === "string" ? record.completedAt : undefined,
			agentScope:
				record.agentScope === "project" || record.agentScope === "both" || record.agentScope === "user"
					? record.agentScope
					: "user",
			projectAgentsDir: null,
			results: [singleResult],
		};
	}
	return undefined;
}

function matchesBackgroundStateSession(state: BackgroundTaskState, sessionId: string): boolean {
	return state.results.some((result) => result.sessionId === sessionId);
}

function readBackgroundState(
	ctx: { sessionManager: { getEntries(): Array<any> } },
	sessionId: string,
): BackgroundTaskState | undefined {
	const entries = ctx.sessionManager.getEntries();
	for (let i = entries.length - 1; i >= 0; i--) {
		const entry = entries[i];
		if (entry.type === "custom" && entry.customType === BACKGROUND_ENTRY) {
			const state = normalizeTaskState(entry.data);
			if (state && matchesBackgroundStateSession(state, sessionId)) {
				return state;
			}
		}
	}
	return undefined;
}

function listRecordedTaskStates(ctx: { sessionManager: { getEntries(): Array<any> } }): BackgroundTaskState[] {
	const entries = ctx.sessionManager.getEntries();
	const byTaskId = new Map<string, BackgroundTaskState>();
	for (let i = entries.length - 1; i >= 0; i--) {
		const entry = entries[i];
		if (entry.type === "custom" && entry.customType === BACKGROUND_ENTRY) {
			const state = normalizeTaskState(entry.data);
			if (state && !byTaskId.has(state.taskId)) {
				byTaskId.set(state.taskId, state);
			}
		}
	}
	return Array.from(byTaskId.values()).sort((a, b) => b.startedAt.localeCompare(a.startedAt));
}

function persistBackgroundState(pi: ExtensionAPI, state: BackgroundTaskState): void {
	pi.appendEntry(BACKGROUND_ENTRY, state);
}

let cachedBackgroundDebugEnabled: boolean | undefined;

function isBackgroundDebugEnabled(): boolean {
	if (cachedBackgroundDebugEnabled !== undefined) {
		return cachedBackgroundDebugEnabled;
	}
	try {
		if (!fs.existsSync(SUBAGENT_CONFIG_PATH)) {
			cachedBackgroundDebugEnabled = false;
			return cachedBackgroundDebugEnabled;
		}
		const raw = fs.readFileSync(SUBAGENT_CONFIG_PATH, "utf-8");
		const parsed = JSON.parse(raw) as unknown;
		if (!parsed || typeof parsed !== "object") {
			cachedBackgroundDebugEnabled = false;
			return cachedBackgroundDebugEnabled;
		}
		cachedBackgroundDebugEnabled = (parsed as Record<string, unknown>).debug_log === "on";
		return cachedBackgroundDebugEnabled;
	} catch {
		cachedBackgroundDebugEnabled = false;
		return cachedBackgroundDebugEnabled;
	}
}

function appendBackgroundDebug(pi: ExtensionAPI, event: string, data: Record<string, unknown>): void {
	if (!isBackgroundDebugEnabled()) {
		return;
	}
	pi.appendEntry(BACKGROUND_DEBUG_ENTRY, {
		timestamp: new Date().toISOString(),
		event,
		...data,
	});
}

function aggregateBackgroundStatus(results: SingleResult[]): BackgroundTaskStatus {
	if (results.some((result) => result.exitCode === -1)) return "running";
	if (results.some(isFailedResult)) return "failed";
	return "completed";
}

function formatTaskLabel(result: SingleResult): string {
	if (result.step !== undefined) {
		return `Step ${result.step} (${result.agent})`;
	}
	return result.agent;
}

function formatBackgroundNotification(
	result: SingleResult,
	summaryText: string,
	status: BackgroundTaskStatus,
	durationSeconds: string,
	label?: string,
	taskId?: string,
	completionNote?: string,
): string {
	const lines = ["[system] 子代理已完成"];
	if (label) lines.push(`Item: ${label}`);
	lines.push(`Agent: ${result.agent}`);
	lines.push(`Task: ${summaryText}`);
	lines.push(`Status: ${status}`);
	lines.push(`Duration: ${durationSeconds}s`);
	if (taskId) lines.push(`Task ID: ${taskId}`);
	lines.push(`Session ID: ${result.sessionId ?? "unknown"}`);
	if (completionNote) lines.push(completionNote);
	return lines.join("\n");
}

async function loadResultFromSession(sessionId: string, cwd: string): Promise<SingleResult> {
	const continued = await resolveContinuedSession(sessionId, cwd);
	const mgr = SessionManager.open(continued.path);
	const header = mgr.getHeader();
	const name = mgr.getSessionName();
	const messages = mgr
		.getEntries()
		.filter((entry) => entry.type === "message")
		.map((entry) => entry.message as Message);
	const summary = summarizeMessages(messages);
	return {
		agent: name?.match(/^\[子代理\]-([^-]+)/)?.[1] ?? "unknown",
		agentSource: "unknown",
		task: (() => {
			const firstUser = messages.find((msg) => msg.role === "user");
			if (!firstUser) return "";
			if (typeof firstUser.content === "string") {
				return firstUser.content.startsWith("Task: ") ? firstUser.content.slice(6) : firstUser.content;
			}
			const textPart = firstUser.content.find((part) => part.type === "text");
			const text = textPart?.type === "text" ? textPart.text : "";
			return text.startsWith("Task: ") ? text.slice(6) : text;
		})(),
		exitCode: summary.stopReason === "error" || summary.stopReason === "aborted" ? 1 : 0,
		messages,
		stderr: "",
		usage: summary.usage,
		model: summary.model,
		stopReason: summary.stopReason,
		errorMessage: summary.errorMessage,
		sessionId: header?.id ?? sessionId,
		sessionFile: mgr.getSessionFile(),
		sessionName: name,
	};
}

function createPendingResult(
	agent: string,
	task: string,
	taskSummary: string | undefined,
	step?: number,
): SingleResult {
	return {
		agent,
		agentSource: "unknown",
		task,
		taskSummary,
		exitCode: -1,
		messages: [],
		stderr: "",
		usage: createEmptyUsage(),
		step,
	};
}

async function loadLatestBackgroundResults(state: BackgroundTaskState, cwd: string): Promise<SingleResult[]> {
	return Promise.all(
		state.results.map(async (result) => {
			if (!result.sessionId) return result;
			try {
				const latest = await loadResultFromSession(result.sessionId, cwd);
				return {
					...result,
					...latest,
					agent: result.agent,
					agentSource: result.agentSource !== "unknown" ? result.agentSource : latest.agentSource,
					task: result.task,
					taskSummary: result.taskSummary,
					step: result.step,
				};
			} catch {
				return result;
			}
		}),
	);
}

function formatAggregateSessionFooter(results: SingleResult[]): string {
	const sessionLines = results
		.filter((result) => result.sessionId)
		.map((result) => {
			const label = formatTaskLabel(result);
			const parts = [`- ${label}: ${result.sessionId}`];
			if (result.sessionName) parts.push(` (${result.sessionName})`);
			return parts.join("");
		});
	if (sessionLines.length === 0) return "";
	return `\n\nSessions:\n${sessionLines.join("\n")}`;
}

function formatAggregateResultText(
	mode: "single" | "parallel" | "chain",
	results: SingleResult[],
	status: BackgroundTaskStatus,
): string {
	if (mode === "single") {
		const result = results[0];
		const output = getResultOutput(result);
		const statusLine = status === "running" ? "\n\nStatus: still running" : "";
		return `${output}${statusLine}${formatSessionFooter(result)}`;
	}
	if (mode === "chain") {
		const completed = results.filter((result) => result.exitCode !== -1).length;
		const header =
			status === "running"
				? `Chain: ${completed}/${results.length} steps done, ${results.length - completed} running`
				: `Chain: ${completed}/${results.length} steps finished`;
		const lines = results.map((result) => {
			const itemStatus = result.exitCode === -1 ? "running" : isFailedResult(result) ? "failed" : "completed";
			return `### ${formatTaskLabel(result)} [${itemStatus}]\n${getResultOutput(result)}`;
		});
		return `${header}\n\n${lines.join("\n\n")}${formatAggregateSessionFooter(results)}`;
	}
	const completed = results.filter((result) => result.exitCode !== -1).length;
	const header =
		status === "running"
			? `Parallel: ${completed}/${results.length} done, ${results.length - completed} running`
			: `Parallel: ${results.filter((result) => !isFailedResult(result)).length}/${results.length} succeeded`;
	const lines = results.map((result) => {
		const itemStatus = result.exitCode === -1 ? "running" : isFailedResult(result) ? "failed" : "completed";
		return `### ${formatTaskLabel(result)} [${itemStatus}]\n${getResultOutput(result)}`;
	});
	return `${header}\n\n${lines.join("\n\n")}${formatAggregateSessionFooter(results)}`;
}

function formatBackgroundStartText(state: BackgroundTaskState): string {
	const status =
		state.mode === "single"
			? "Subagent started in background and is still running."
			: `Background ${state.mode} subagent started and is still running.`;
	return `${status}${formatAggregateSessionFooter(state.results)}`;
}

function persistForegroundTaskState(
	pi: ExtensionAPI,
	mode: "single" | "parallel" | "chain",
	agentScope: AgentScope,
	projectAgentsDir: string | null,
	results: SingleResult[],
	status: BackgroundTaskStatus,
	startedAt: string,
): void {
	persistBackgroundState(
		pi,
		toBackgroundState(randomUUID(), mode, "foreground", agentScope, projectAgentsDir, results, status, startedAt),
	);
}

function getTaskSummaryText(state: BackgroundTaskState): string {
	return (
		state.results.find((result) => result.taskSummary?.trim())?.taskSummary?.trim() ??
		chooseTaskSummary(
			state.results.map((result) => result.task).join(state.mode === "chain" ? " -> " : " | "),
			undefined,
		)
	);
}

function matchesTaskIdFilter(taskId: string, filter: string | string[] | undefined): boolean {
	if (filter === undefined) return true;
	const values = Array.isArray(filter) ? filter : [filter];
	const normalized = new Set(values.map((value) => value.trim()).filter((value) => value.length > 0));
	if (normalized.size === 0) return true;
	for (const value of normalized) {
		if (taskId.includes(value)) return true;
	}
	return false;
}

function matchesTaskSummaryFilter(summaryText: string, filter: string | undefined): boolean {
	if (filter === undefined) return true;
	const normalized = filter.trim().toLowerCase();
	if (!normalized) return true;
	return summaryText.toLowerCase().includes(normalized);
}

function formatTaskList(state: BackgroundTaskState): string {
	const summaryText = getTaskSummaryText(state);
	const header = [
		`- taskId: ${state.taskId}`,
		`taskSummary: ${summaryText}`,
		`runKind: ${state.runKind}`,
		`mode: ${state.mode}`,
		`status: ${state.status}`,
		`startedAt: ${state.startedAt}`,
	];
	if (state.completedAt) header.push(`completedAt: ${state.completedAt}`);
	for (const result of state.results) {
		const relation = state.mode === "single" ? "root" : formatTaskLabel(result);
		const itemStatus = result.exitCode === -1 ? "running" : isFailedResult(result) ? "failed" : "completed";
		header.push(
			`  - item: ${relation}; agent: ${result.agent}; status: ${itemStatus}; sessionId: ${result.sessionId ?? "(none)"}`,
		);
	}
	return header.join("\n");
}

type OnUpdateCallback = (partial: AgentToolResult<SubagentDetails>) => void;

type RequestedModel = {
	provider: string;
	id: string;
	thinkingLevel?: ModelThinkingLevel;
};

function formatModelRef(model: { provider: string; id: string }): string {
	return `${model.provider}/${model.id}`;
}

function parseRequestedModel(
	value: string,
	ctx: {
		model: { provider: string; id: string } | undefined;
		modelRegistry: { getAll(): Array<{ provider: string; id: string }> };
	},
): RequestedModel {
	const trimmed = value.trim();
	if (!trimmed) {
		throw new Error("model must be a non-empty string.");
	}
	if (trimmed === "current") {
		if (!ctx.model) {
			throw new Error('No current model is active, so model="current" cannot be resolved.');
		}
		return { provider: ctx.model.provider, id: ctx.model.id };
	}

	const slashIndex = trimmed.indexOf("/");
	if (slashIndex <= 0 || slashIndex === trimmed.length - 1) {
		throw new Error(`Invalid model "${trimmed}". Use "current" or "provider/modelId".`);
	}

	const provider = trimmed.slice(0, slashIndex);
	const id = trimmed.slice(slashIndex + 1);
	const found = ctx.modelRegistry.getAll().find((model) => model.provider === provider && model.id === id);
	if (!found) {
		throw new Error(`Model not found: ${trimmed}. Use list_subagent_models to inspect available models.`);
	}
	return { provider, id };
}

function chooseTaskSummary(task: string, taskSummary: string | undefined): string {
	const explicit = taskSummary?.trim();
	if (explicit) return explicit;
	const oneLineTask = task.replace(/\s+/g, " ").trim();
	const maxTaskLength = 80;
	return oneLineTask.length > maxTaskLength
		? `${oneLineTask.slice(0, maxTaskLength - 3).trimEnd()}...`
		: oneLineTask || "(empty task)";
}

function buildSubagentSessionName(agentName: string, task: string, taskSummary: string | undefined): string {
	return `[子代理]-${agentName}-${chooseTaskSummary(task, taskSummary)}`;
}

function pickMatchingSession(sessions: SessionInfo[], sessionId: string, scopeLabel: string): SessionInfo | undefined {
	const exactMatches = sessions.filter((session) => session.id === sessionId);
	if (exactMatches.length > 1) {
		throw new Error(`Multiple ${scopeLabel} sessions matched exact id ${sessionId}.`);
	}
	if (exactMatches.length === 1) {
		return exactMatches[0];
	}
	const prefixMatches = sessions.filter((session) => session.id.startsWith(sessionId));
	if (prefixMatches.length > 1) {
		throw new Error(`Ambiguous sessionId ${sessionId}. Multiple ${scopeLabel} sessions match this prefix.`);
	}
	return prefixMatches[0];
}

async function resolveContinuedSession(
	sessionId: string,
	currentCwd: string,
): Promise<Pick<SessionInfo, "id" | "cwd" | "path">> {
	const trimmed = sessionId.trim();
	if (!trimmed) {
		throw new Error("sessionId must be a non-empty string.");
	}
	const localMatch = pickMatchingSession(await SessionManager.list(currentCwd), trimmed, "local");
	if (localMatch) {
		return { id: localMatch.id, cwd: localMatch.cwd, path: localMatch.path };
	}
	const globalMatch = pickMatchingSession(await SessionManager.listAll(), trimmed, "global");
	if (globalMatch) {
		return { id: globalMatch.id, cwd: globalMatch.cwd, path: globalMatch.path };
	}
	throw new Error(`Session not found: ${trimmed}.`);
}

async function renameSubagentSession(
	sessionId: string,
	sessionName: string,
	sessionCwd: string,
): Promise<string | undefined> {
	const sessions = await SessionManager.list(sessionCwd);
	const target = sessions.find((session) => session.id === sessionId);
	if (!target) {
		return undefined;
	}
	const mgr = SessionManager.open(target.path);
	mgr.appendSessionInfo(sessionName);
	return target.path;
}

type SingleAgentRunConfig = {
	defaultCwd: string;
	agents: AgentConfig[];
	agentName: string;
	task: string;
	taskSummary?: string;
	cwd: string | undefined;
	continuedSession: Pick<SessionInfo, "id" | "cwd" | "path"> | undefined;
	step: number | undefined;
	signal: AbortSignal | undefined;
	onUpdate: OnUpdateCallback | undefined;
	makeDetails: (results: SingleResult[]) => SubagentDetails;
	requestedModel: RequestedModel | undefined;
	saveSession: boolean;
};

async function runSingleAgent(config: SingleAgentRunConfig): Promise<SingleResult> {
	const {
		defaultCwd,
		agents,
		agentName,
		task,
		taskSummary,
		cwd,
		continuedSession,
		step,
		signal,
		onUpdate,
		makeDetails,
		requestedModel,
		saveSession,
	} = config;
	const agent = agents.find((a) => a.name === agentName);

	if (!agent) {
		const available = agents.map((a) => `"${a.name}"`).join(", ") || "none";
		return {
			agent: agentName,
			agentSource: "unknown",
			task,
			taskSummary,
			exitCode: 1,
			messages: [],
			stderr: `Unknown agent: "${agentName}". Available agents: ${available}.`,
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 },
			step,
		};
	}

	const args: string[] = ["--mode", "json", "-p"];
	if (continuedSession) args.push("--session", continuedSession.id);
	else if (!saveSession) args.push("--no-session");
	const selectedModel = requestedModel ? formatModelRef(requestedModel) : continuedSession ? undefined : agent.model;
	if (selectedModel) args.push("--model", selectedModel);
	if (requestedModel?.thinkingLevel && requestedModel.thinkingLevel !== "off") {
		args.push("--thinking", requestedModel.thinkingLevel);
	}
	if (agent.tools && agent.tools.length > 0) args.push("--tools", agent.tools.join(","));

	let tmpPromptDir: string | null = null;
	let tmpPromptPath: string | null = null;

	const currentResult: SingleResult = {
		agent: agentName,
		agentSource: agent.source,
		task,
		taskSummary,
		exitCode: 0,
		messages: [],
		stderr: "",
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 },
		model: selectedModel,
		step,
	};
	const sessionCwd = continuedSession?.cwd ?? cwd ?? defaultCwd;
	const desiredSessionName = saveSession ? buildSubagentSessionName(agentName, task, taskSummary) : undefined;

	const emitUpdate = () => {
		if (onUpdate) {
			onUpdate({
				content: [{ type: "text", text: getFinalOutput(currentResult.messages) || "(running...)" }],
				details: makeDetails([currentResult]),
			});
		}
	};

	try {
		if (agent.systemPrompt.trim()) {
			const tmp = await writePromptToTempFile(agent.name, agent.systemPrompt);
			tmpPromptDir = tmp.dir;
			tmpPromptPath = tmp.filePath;
			args.push("--append-system-prompt", tmpPromptPath);
		}

		args.push(`Task: ${task}`);
		let wasAborted = false;

		const exitCode = await new Promise<number>((resolve) => {
			const invocation = getPiInvocation(args);
			const proc = spawn(invocation.command, invocation.args, {
				cwd: sessionCwd,
				shell: false,
				stdio: ["ignore", "pipe", "pipe"],
			});
			let buffer = "";

			const processLine = (line: string) => {
				if (!line.trim()) return;
				let event: any;
				try {
					event = JSON.parse(line);
				} catch {
					return;
				}

				if (event.type === "session") {
					if (typeof event.id === "string") currentResult.sessionId = event.id;
					if (typeof event.name === "string") currentResult.sessionName = event.name;
					if (typeof event.sessionFile === "string") currentResult.sessionFile = event.sessionFile;
					return;
				}

				if (event.type === "message_end" && event.message) {
					const msg = event.message as Message;
					currentResult.messages.push(msg);

					if (msg.role === "assistant") {
						currentResult.usage.turns++;
						const usage = msg.usage;
						if (usage) {
							currentResult.usage.input += usage.input || 0;
							currentResult.usage.output += usage.output || 0;
							currentResult.usage.cacheRead += usage.cacheRead || 0;
							currentResult.usage.cacheWrite += usage.cacheWrite || 0;
							currentResult.usage.cost += usage.cost?.total || 0;
							currentResult.usage.contextTokens = usage.totalTokens || 0;
						}
						if (!currentResult.model && msg.model) currentResult.model = msg.model;
						if (msg.stopReason) currentResult.stopReason = msg.stopReason;
						if (msg.errorMessage) currentResult.errorMessage = msg.errorMessage;
					}
					emitUpdate();
				}

				if (event.type === "tool_result_end" && event.message) {
					currentResult.messages.push(event.message as Message);
					emitUpdate();
				}
			};

			proc.stdout.on("data", (data) => {
				buffer += data.toString();
				const lines = buffer.split("\n");
				buffer = lines.pop() || "";
				for (const line of lines) processLine(line);
			});

			proc.stderr.on("data", (data) => {
				currentResult.stderr += data.toString();
			});

			proc.on("close", (code) => {
				if (buffer.trim()) processLine(buffer);
				resolve(code ?? 0);
			});

			proc.on("error", () => {
				resolve(1);
			});

			if (signal) {
				const killProc = () => {
					wasAborted = true;
					proc.kill("SIGTERM");
					setTimeout(() => {
						if (!proc.killed) proc.kill("SIGKILL");
					}, 5000);
				};
				if (signal.aborted) killProc();
				else signal.addEventListener("abort", killProc, { once: true });
			}
		});

		currentResult.exitCode = exitCode;
		if (saveSession && currentResult.sessionId && desiredSessionName) {
			const renamedPath = await renameSubagentSession(currentResult.sessionId, desiredSessionName, sessionCwd);
			currentResult.sessionName = desiredSessionName;
			if (renamedPath) currentResult.sessionFile = renamedPath;
		}
		if (wasAborted) throw new Error("Subagent was aborted");
		return currentResult;
	} finally {
		if (tmpPromptPath)
			try {
				fs.unlinkSync(tmpPromptPath);
			} catch {
				/* ignore */
			}
		if (tmpPromptDir)
			try {
				fs.rmdirSync(tmpPromptDir);
			} catch {
				/* ignore */
			}
	}
}

type BackgroundSingleHandle = {
	startedResult: SingleResult;
	client: RpcClient;
	completion: Promise<SingleResult>;
};

type ActiveBackgroundTaskController = {
	mode: "single" | "parallel" | "chain";
	clients: Map<string, RpcClient>;
	results: Map<string, SingleResult>;
	pendingSteers: Map<string, number>;
};

const activeBackgroundTaskControllers = new Map<string, ActiveBackgroundTaskController>();

function cleanupTempPrompt(tmpPromptPath: string | null, tmpPromptDir: string | null): void {
	if (tmpPromptPath)
		try {
			fs.unlinkSync(tmpPromptPath);
		} catch {
			/* ignore */
		}
	if (tmpPromptDir)
		try {
			fs.rmdirSync(tmpPromptDir);
		} catch {
			/* ignore */
		}
}

function formatAggregateCompletionNotification(
	mode: "single" | "parallel" | "chain",
	results: SingleResult[],
	summaryText: string,
	status: BackgroundTaskStatus,
	durationSeconds: string,
	taskId: string,
): string {
	const lines = [
		"[system] 子代理已完成",
		`Mode: ${mode}`,
		`Task: ${summaryText}`,
		`Status: ${status}`,
		`Duration: ${durationSeconds}s`,
		`Task ID: ${taskId}`,
	];
	for (const result of results) {
		if (result.sessionId) lines.push(`${formatTaskLabel(result)} Session ID: ${result.sessionId}`);
	}
	return lines.join("\n");
}

function sendBackgroundItemNotification(
	pi: ExtensionAPI,
	result: SingleResult,
	status: BackgroundTaskStatus,
	startedAt: string,
	label?: string,
	taskId?: string,
	completionNote?: string,
): void {
	const durationMs = Math.max(0, Date.now() - Date.parse(startedAt));
	const durationSeconds = (durationMs / 1000).toFixed(1);
	const summaryText = result.taskSummary ?? chooseTaskSummary(result.task, result.taskSummary);
	pi.sendMessage(
		{
			customType: BACKGROUND_NOTIFICATION_ENTRY,
			content: formatBackgroundNotification(
				result,
				summaryText,
				status,
				durationSeconds,
				label,
				taskId,
				completionNote,
			),
			display: true,
			details: {
				kind: "item",
				agent: result.agent,
				task: summaryText,
				status,
				durationSeconds,
				sessionId: result.sessionId,
				label,
				taskId,
				completionNote,
			},
		},
		{ deliverAs: "steer" },
	);
}

function sendBackgroundAggregateNotification(
	pi: ExtensionAPI,
	mode: "single" | "parallel" | "chain",
	results: SingleResult[],
	status: BackgroundTaskStatus,
	startedAt: string,
	taskSummary: string | undefined,
	taskId: string,
): void {
	const durationMs = Math.max(0, Date.now() - Date.parse(startedAt));
	const durationSeconds = (durationMs / 1000).toFixed(1);
	const summaryText = chooseTaskSummary(
		results.map((result) => result.task).join(mode === "chain" ? " -> " : " | "),
		taskSummary ?? `${mode}(${results.length})`,
	);
	pi.sendMessage(
		{
			customType: BACKGROUND_NOTIFICATION_ENTRY,
			content: formatAggregateCompletionNotification(mode, results, summaryText, status, durationSeconds, taskId),
			display: true,
			details: {
				kind: "aggregate",
				mode,
				task: summaryText,
				status,
				durationSeconds,
				taskId,
				results: results.map((result) => ({
					agent: result.agent,
					sessionId: result.sessionId,
					step: result.step,
				})),
			},
		},
		{ deliverAs: "steer" },
	);
}

function registerBackgroundClient(
	taskId: string,
	mode: "single" | "parallel" | "chain",
	result: SingleResult,
	client: RpcClient,
): void {
	if (!result.sessionId) return;
	const controller = activeBackgroundTaskControllers.get(taskId) ?? {
		mode,
		clients: new Map<string, RpcClient>(),
		results: new Map<string, SingleResult>(),
		pendingSteers: new Map<string, number>(),
	};
	controller.mode = mode;
	controller.clients.set(result.sessionId, client);
	controller.results.set(result.sessionId, result);
	controller.pendingSteers.set(result.sessionId, controller.pendingSteers.get(result.sessionId) ?? 0);
	activeBackgroundTaskControllers.set(taskId, controller);
}

function unregisterBackgroundClient(taskId: string, sessionId: string): void {
	const controller = activeBackgroundTaskControllers.get(taskId);
	if (!controller) return;
	controller.clients.delete(sessionId);
	controller.results.delete(sessionId);
	controller.pendingSteers.delete(sessionId);
	if (controller.clients.size === 0) {
		activeBackgroundTaskControllers.delete(taskId);
	}
}

function getSteerClientForBackgroundTask(
	state: BackgroundTaskState,
	requestedSessionId: string,
): RpcClient | undefined {
	const controller = activeBackgroundTaskControllers.get(state.taskId);
	if (!controller) return undefined;
	const direct = controller.clients.get(requestedSessionId);
	if (direct) return direct;
	if ((state.mode === "single" || state.mode === "chain") && controller.clients.size === 1) {
		return Array.from(controller.clients.values())[0];
	}
	return undefined;
}

function getLiveBackgroundResults(state: BackgroundTaskState): SingleResult[] | undefined {
	const controller = activeBackgroundTaskControllers.get(state.taskId);
	if (!controller) return undefined;
	return state.results.map((result) => {
		if (!result.sessionId) return result;
		return controller.results.get(result.sessionId) ?? result;
	});
}

function incrementPendingSteer(state: BackgroundTaskState, sessionId: string): void {
	const controller = activeBackgroundTaskControllers.get(state.taskId);
	if (!controller) return;
	controller.pendingSteers.set(sessionId, (controller.pendingSteers.get(sessionId) ?? 0) + 1);
}

function consumePendingSteer(taskId: string, sessionId: string): boolean {
	const controller = activeBackgroundTaskControllers.get(taskId);
	if (!controller) return false;
	const current = controller.pendingSteers.get(sessionId) ?? 0;
	if (current <= 0) return false;
	controller.pendingSteers.set(sessionId, current - 1);
	return true;
}

function updateResultSummary(result: SingleResult): void {
	const summary = summarizeMessages(result.messages);
	result.usage = summary.usage;
	result.model = result.model ?? summary.model;
	result.stopReason = summary.stopReason;
	result.errorMessage = summary.errorMessage;
}

async function waitForBackgroundClientToBecomeIdle(client: RpcClient, timeoutMs = 5000): Promise<void> {
	const deadline = Date.now() + timeoutMs;
	while (true) {
		const state = await client.getState();
		if (!state.isStreaming && state.pendingMessageCount === 0) {
			return;
		}
		if (Date.now() >= deadline) {
			throw new Error(
				`Timed out waiting for background RPC client to become idle (isStreaming=${state.isStreaming}, pendingMessageCount=${state.pendingMessageCount}).`,
			);
		}
		await new Promise((resolve) => setTimeout(resolve, 100));
	}
}

async function resolveReadableBackgroundState(
	pi: ExtensionAPI,
	state: BackgroundTaskState,
	cwd: string,
): Promise<BackgroundTaskState> {
	let latestResults: SingleResult[];
	if (state.status === "running") {
		const liveResults = getLiveBackgroundResults(state);
		if (liveResults) {
			const liveStatus = aggregateBackgroundStatus(liveResults);
			if (liveStatus !== "running") {
				latestResults = liveResults;
			} else {
				const sessionResults = await loadLatestBackgroundResults(state, cwd);
				const sessionStatus = aggregateBackgroundStatus(sessionResults);
				latestResults = sessionStatus === "running" ? liveResults : sessionResults;
			}
		} else {
			latestResults = await loadLatestBackgroundResults(state, cwd);
		}
	} else {
		latestResults = await loadLatestBackgroundResults(state, cwd);
	}
	const latestStatus = aggregateBackgroundStatus(latestResults);
	if (latestStatus === state.status && latestResults === state.results) {
		return state;
	}
	const refreshedState: BackgroundTaskState = {
		...state,
		status: latestStatus,
		results: latestResults,
		completedAt: latestStatus === "running" ? undefined : (state.completedAt ?? new Date().toISOString()),
	};
	persistBackgroundState(pi, refreshedState);
	return refreshedState;
}

function applyBackgroundEvent(result: SingleResult, event: AgentEvent): void {
	if (event.type === "message_end") {
		result.messages.push(event.message as Message);
		updateResultSummary(result);
	}
}

async function launchSingleAgentInBackground(
	pi: ExtensionAPI,
	taskId: string,
	config: SingleAgentRunConfig,
): Promise<BackgroundSingleHandle> {
	const { defaultCwd, agents, agentName, task, taskSummary, cwd, continuedSession, requestedModel, step } = config;
	const agent = agents.find((item) => item.name === agentName);
	if (!agent) {
		throw new Error(`Unknown agent: "${agentName}".`);
	}

	const selectedModel = requestedModel ? formatModelRef(requestedModel) : continuedSession ? undefined : agent.model;
	const sessionCwd = continuedSession?.cwd ?? cwd ?? defaultCwd;
	const desiredSessionName = buildSubagentSessionName(agentName, task, taskSummary);
	const args: string[] = [];
	if (continuedSession) args.push("--session", continuedSession.id);
	if (selectedModel) args.push("--model", selectedModel);
	if (requestedModel?.thinkingLevel && requestedModel.thinkingLevel !== "off") {
		args.push("--thinking", requestedModel.thinkingLevel);
	}
	if (agent.tools && agent.tools.length > 0) args.push("--tools", agent.tools.join(","));

	let tmpPromptDir: string | null = null;
	let tmpPromptPath: string | null = null;
	if (agent.systemPrompt.trim()) {
		const tmp = await writePromptToTempFile(agent.name, agent.systemPrompt);
		tmpPromptDir = tmp.dir;
		tmpPromptPath = tmp.filePath;
		args.push("--append-system-prompt", tmpPromptPath);
	}

	const client = new RpcClient({
		cliPath: process.argv[1],
		cwd: sessionCwd,
		args,
	});

	try {
		await client.start();
		appendBackgroundDebug(pi, "rpc-client-started", {
			taskId,
			agentName,
			taskSummary,
			sessionCwd,
		});
		let state = await client.getState();
		if (desiredSessionName) {
			await client.setSessionName(desiredSessionName);
			state = await client.getState();
		}

		const startedResult: SingleResult = {
			agent: agentName,
			agentSource: agent.source,
			task,
			taskSummary,
			exitCode: -1,
			messages: [],
			stderr: "",
			usage: createEmptyUsage(),
			model: selectedModel,
			step,
			sessionId: state.sessionId,
			sessionFile: state.sessionFile,
			sessionName: desiredSessionName || state.sessionName,
		};

		let settleCompletion: ((result: SingleResult) => void) | undefined;
		let rejectCompletion: ((error: Error) => void) | undefined;
		let settled = false;
		const finalResult: SingleResult = {
			...startedResult,
			exitCode: -1,
			messages: [],
			stderr: "",
			usage: createEmptyUsage(),
		};
		const completion = new Promise<SingleResult>((resolve, reject) => {
			settleCompletion = resolve;
			rejectCompletion = reject;
		});

		const unsubscribe = client.onEvent((event) => {
			appendBackgroundDebug(pi, "rpc-event", {
				taskId,
				sessionId: startedResult.sessionId,
				eventType: event.type,
			});
			applyBackgroundEvent(finalResult, event);
			if (startedResult.sessionId) {
				for (const controller of activeBackgroundTaskControllers.values()) {
					if (controller.results.has(startedResult.sessionId)) {
						controller.results.set(startedResult.sessionId, { ...finalResult });
					}
				}
				if (event.type === "turn_start" && consumePendingSteer(taskId, startedResult.sessionId)) {
					appendBackgroundDebug(pi, "pending-steer-consumed-on-turn-start", {
						taskId,
						sessionId: startedResult.sessionId,
					});
				}
			}
			if (event.type === "agent_end" && !settled) {
				void (async () => {
					if (startedResult.sessionId) {
						const controller = activeBackgroundTaskControllers.get(taskId);
						const pendingSteerCount = controller?.pendingSteers.get(startedResult.sessionId) ?? 0;
						if (pendingSteerCount > 0) {
							appendBackgroundDebug(pi, "agent-end-deferred-for-pending-steer", {
								taskId,
								sessionId: startedResult.sessionId,
								pendingSteerCount,
							});
							return;
						}
					}
					appendBackgroundDebug(pi, "agent-end-before-idle-wait", {
						taskId,
						sessionId: startedResult.sessionId,
						state: await client.getState(),
					});
					await waitForBackgroundClientToBecomeIdle(client);
					appendBackgroundDebug(pi, "agent-end-after-idle-wait", {
						taskId,
						sessionId: startedResult.sessionId,
						state: await client.getState(),
					});
					settled = true;
					updateResultSummary(finalResult);
					appendBackgroundDebug(pi, "completion-resolve", {
						taskId,
						sessionId: startedResult.sessionId,
						stopReason: finalResult.stopReason,
						messageCount: finalResult.messages.length,
					});
					finalResult.stderr = client.getStderr();
					finalResult.exitCode = isFailedResult(finalResult) ? 1 : 0;
					unsubscribe();
					cleanupTempPrompt(tmpPromptPath, tmpPromptDir);
					void client.stop().finally(() => settleCompletion?.({ ...finalResult }));
				})().catch((error) => {
					appendBackgroundDebug(pi, "completion-error", {
						taskId,
						sessionId: startedResult.sessionId,
						error: error instanceof Error ? error.message : String(error),
					});
					if (!settled) {
						settled = true;
						unsubscribe();
						cleanupTempPrompt(tmpPromptPath, tmpPromptDir);
						void client.stop().finally(() => {
							finalResult.stderr =
								`${client.getStderr()}\n${error instanceof Error ? error.message : String(error)}`.trim();
							finalResult.stopReason = "error";
							finalResult.exitCode = 1;
							rejectCompletion?.(error instanceof Error ? error : new Error(String(error)));
						});
					}
				});
			}
		});

		try {
			await client.prompt(`Task: ${task}`);
		} catch (error) {
			if (!settled) {
				settled = true;
				unsubscribe();
				finalResult.stderr = client.getStderr();
				cleanupTempPrompt(tmpPromptPath, tmpPromptDir);
				try {
					await client.stop();
				} catch {
					// ignore
				}
				rejectCompletion?.(error instanceof Error ? error : new Error(String(error)));
			}
			throw error;
		}

		return { startedResult, client, completion };
	} catch (error) {
		cleanupTempPrompt(tmpPromptPath, tmpPromptDir);
		try {
			await client.stop();
		} catch {
			// ignore
		}
		throw error;
	}
}

async function startSingleAgentInBackground(
	pi: ExtensionAPI,
	agentScope: AgentScope,
	projectAgentsDir: string | null,
	config: SingleAgentRunConfig,
): Promise<BackgroundTaskState> {
	const taskId = randomUUID();
	const startedAt = new Date().toISOString();
	const handle = await launchSingleAgentInBackground(pi, taskId, config);
	if (handle.startedResult.sessionId) {
		registerBackgroundClient(taskId, "single", handle.startedResult, handle.client);
	}
	const state = toBackgroundState(
		taskId,
		"single",
		"background",
		agentScope,
		projectAgentsDir,
		[handle.startedResult],
		"running",
		startedAt,
	);
	persistBackgroundState(pi, state);
	void (async () => {
		try {
			appendBackgroundDebug(pi, "await-background-completion", {
				taskId,
				sessionId: handle.startedResult.sessionId,
			});
			const finalResult = await handle.completion;
			const status = isFailedResult(finalResult) ? "failed" : "completed";
			appendBackgroundDebug(pi, "background-completion-finished", {
				taskId,
				sessionId: finalResult.sessionId,
				status,
				stopReason: finalResult.stopReason,
				messageCount: finalResult.messages.length,
			});
			persistBackgroundState(
				pi,
				toBackgroundState(
					taskId,
					"single",
					"background",
					agentScope,
					projectAgentsDir,
					[finalResult],
					status,
					startedAt,
				),
			);
			appendBackgroundDebug(pi, "background-notification-send-attempt", {
				taskId,
				sessionId: finalResult.sessionId,
				status,
			});
			sendBackgroundItemNotification(pi, finalResult, status, startedAt, undefined, taskId);
			appendBackgroundDebug(pi, "background-notification-send-returned", {
				taskId,
				sessionId: finalResult.sessionId,
				status,
			});
		} finally {
			if (handle.startedResult.sessionId) {
				unregisterBackgroundClient(taskId, handle.startedResult.sessionId);
			}
		}
	})();
	return state;
}

async function startParallelAgentsInBackground(
	pi: ExtensionAPI,
	agentScope: AgentScope,
	projectAgentsDir: string | null,
	notifyMode: BackgroundNotifyMode,
	params: {
		defaultCwd: string;
		agents: AgentConfig[];
		tasks: Array<{ agent: string; task: string; cwd?: string }>;
		taskSummary: string | undefined;
		continuedSession: Pick<SessionInfo, "id" | "cwd" | "path"> | undefined;
		requestedModel: RequestedModel | undefined;
	},
): Promise<BackgroundTaskState> {
	const taskId = randomUUID();
	const startedAt = new Date().toISOString();
	const results = params.tasks.map((task) => createPendingResult(task.agent, task.task, params.taskSummary));
	persistBackgroundState(
		pi,
		toBackgroundState(
			taskId,
			"parallel",
			"background",
			agentScope,
			projectAgentsDir,
			[...results],
			"running",
			startedAt,
		),
	);

	const handles: Array<BackgroundSingleHandle | undefined> = new Array(params.tasks.length);
	await mapWithConcurrencyLimit(params.tasks, MAX_CONCURRENCY, async (task, index) => {
		try {
			const handle = await launchSingleAgentInBackground(pi, taskId, {
				defaultCwd: params.defaultCwd,
				agents: params.agents,
				agentName: task.agent,
				task: task.task,
				taskSummary: params.taskSummary,
				cwd: task.cwd,
				continuedSession: params.continuedSession,
				step: undefined,
				signal: undefined,
				onUpdate: undefined,
				makeDetails: () => ({ mode: "parallel", agentScope, projectAgentsDir, results: [] }),
				requestedModel: params.requestedModel,
				saveSession: true,
			});
			handles[index] = handle;
			results[index] = handle.startedResult;
			if (handle.startedResult.sessionId) {
				registerBackgroundClient(taskId, "parallel", handle.startedResult, handle.client);
			}
		} catch (error) {
			results[index] = {
				...createPendingResult(task.agent, task.task, params.taskSummary),
				exitCode: 1,
				stderr: error instanceof Error ? error.message : String(error),
				errorMessage: error instanceof Error ? error.message : String(error),
			};
		}
		persistBackgroundState(
			pi,
			toBackgroundState(
				taskId,
				"parallel",
				"background",
				agentScope,
				projectAgentsDir,
				[...results],
				aggregateBackgroundStatus(results),
				startedAt,
			),
		);
	});

	if (!results.some((result) => result.sessionId)) {
		throw new Error("Background parallel subagent could not start any child session.");
	}

	void (async () => {
		await Promise.all(
			handles.map(async (handle, index) => {
				if (!handle) return;
				try {
					const finalResult = await handle.completion;
					results[index] = finalResult;
					const status = aggregateBackgroundStatus(results);
					persistBackgroundState(
						pi,
						toBackgroundState(
							taskId,
							"parallel",
							"background",
							agentScope,
							projectAgentsDir,
							[...results],
							status,
							startedAt,
						),
					);
					if (notifyMode === "each") {
						const itemStatus = isFailedResult(finalResult) ? "failed" : "completed";
						const completionNote =
							aggregateBackgroundStatus(results) !== "running"
								? "All child items in this background parallel task completed."
								: undefined;
						sendBackgroundItemNotification(
							pi,
							finalResult,
							itemStatus,
							startedAt,
							formatTaskLabel(finalResult),
							taskId,
							completionNote,
						);
					}
				} finally {
					if (handle.startedResult.sessionId) {
						unregisterBackgroundClient(taskId, handle.startedResult.sessionId);
					}
				}
			}),
		);
		const finalStatus = aggregateBackgroundStatus(results);
		persistBackgroundState(
			pi,
			toBackgroundState(
				taskId,
				"parallel",
				"background",
				agentScope,
				projectAgentsDir,
				[...results],
				finalStatus,
				startedAt,
			),
		);
		if (notifyMode === "final") {
			sendBackgroundAggregateNotification(
				pi,
				"parallel",
				results,
				finalStatus,
				startedAt,
				params.taskSummary,
				taskId,
			);
		}
	})();

	return toBackgroundState(
		taskId,
		"parallel",
		"background",
		agentScope,
		projectAgentsDir,
		[...results],
		aggregateBackgroundStatus(results),
		startedAt,
	);
}

async function startChainAgentsInBackground(
	pi: ExtensionAPI,
	agentScope: AgentScope,
	projectAgentsDir: string | null,
	notifyMode: BackgroundNotifyMode,
	params: {
		defaultCwd: string;
		agents: AgentConfig[];
		chain: Array<{ agent: string; task: string; cwd?: string }>;
		taskSummary: string | undefined;
		continuedSession: Pick<SessionInfo, "id" | "cwd" | "path"> | undefined;
		requestedModel: RequestedModel | undefined;
	},
): Promise<BackgroundTaskState> {
	const taskId = randomUUID();
	const startedAt = new Date().toISOString();
	const results = params.chain.map((step, index) =>
		createPendingResult(step.agent, step.task, params.taskSummary, index + 1),
	);
	persistBackgroundState(
		pi,
		toBackgroundState(
			taskId,
			"chain",
			"background",
			agentScope,
			projectAgentsDir,
			[...results],
			"running",
			startedAt,
		),
	);

	const firstTask = params.chain[0];
	if (!firstTask) {
		throw new Error("Background chain requires at least one step.");
	}
	const firstHandle = await launchSingleAgentInBackground(pi, taskId, {
		defaultCwd: params.defaultCwd,
		agents: params.agents,
		agentName: firstTask.agent,
		task: firstTask.task,
		taskSummary: params.taskSummary,
		cwd: firstTask.cwd,
		continuedSession: params.continuedSession,
		step: 1,
		signal: undefined,
		onUpdate: undefined,
		makeDetails: () => ({ mode: "chain", agentScope, projectAgentsDir, results: [] }),
		requestedModel: params.requestedModel,
		saveSession: true,
	});
	results[0] = firstHandle.startedResult;
	if (firstHandle.startedResult.sessionId) {
		registerBackgroundClient(taskId, "chain", firstHandle.startedResult, firstHandle.client);
	}
	persistBackgroundState(
		pi,
		toBackgroundState(
			taskId,
			"chain",
			"background",
			agentScope,
			projectAgentsDir,
			[...results],
			"running",
			startedAt,
		),
	);

	void (async () => {
		let previousOutput = "";
		let currentHandle: BackgroundSingleHandle = firstHandle;
		for (let index = 0; index < params.chain.length; index++) {
			try {
				const finalResult = await currentHandle.completion;
				results[index] = finalResult;
				previousOutput = getFinalOutput(finalResult.messages);
				let status = aggregateBackgroundStatus(results);
				if (notifyMode === "each") {
					const itemStatus = isFailedResult(finalResult) ? "failed" : "completed";
					const completionNote =
						index === params.chain.length - 1 || aggregateBackgroundStatus(results) !== "running"
							? "All steps in this background chain task completed."
							: undefined;
					sendBackgroundItemNotification(
						pi,
						finalResult,
						itemStatus,
						startedAt,
						formatTaskLabel(finalResult),
						taskId,
						completionNote,
					);
				}
				if (isFailedResult(finalResult) && index < params.chain.length - 1) {
					for (let skipped = index + 1; skipped < params.chain.length; skipped++) {
						const skippedStep = params.chain[skipped];
						results[skipped] = {
							...createPendingResult(skippedStep.agent, skippedStep.task, params.taskSummary, skipped + 1),
							exitCode: 1,
							stderr: `Skipped because step ${index + 1} failed.`,
							errorMessage: `Skipped because step ${index + 1} failed.`,
						};
					}
					status = "failed";
					persistBackgroundState(
						pi,
						toBackgroundState(
							taskId,
							"chain",
							"background",
							agentScope,
							projectAgentsDir,
							[...results],
							status,
							startedAt,
						),
					);
					break;
				}
				if (index === params.chain.length - 1) {
					persistBackgroundState(
						pi,
						toBackgroundState(
							taskId,
							"chain",
							"background",
							agentScope,
							projectAgentsDir,
							[...results],
							"completed",
							startedAt,
						),
					);
					break;
				}

				const nextIndex = index + 1;
				const nextStep = params.chain[nextIndex];
				const taskWithContext = nextStep.task.replace(/\{previous\}/g, previousOutput);
				results[nextIndex] = createPendingResult(
					nextStep.agent,
					taskWithContext,
					params.taskSummary,
					nextIndex + 1,
				);
				persistBackgroundState(
					pi,
					toBackgroundState(
						taskId,
						"chain",
						"background",
						agentScope,
						projectAgentsDir,
						[...results],
						"running",
						startedAt,
					),
				);
				currentHandle = await launchSingleAgentInBackground(pi, taskId, {
					defaultCwd: params.defaultCwd,
					agents: params.agents,
					agentName: nextStep.agent,
					task: taskWithContext,
					taskSummary: params.taskSummary,
					cwd: nextStep.cwd,
					continuedSession: params.continuedSession,
					step: nextIndex + 1,
					signal: undefined,
					onUpdate: undefined,
					makeDetails: () => ({ mode: "chain", agentScope, projectAgentsDir, results: [] }),
					requestedModel: params.requestedModel,
					saveSession: true,
				});
				results[nextIndex] = currentHandle.startedResult;
				if (currentHandle.startedResult.sessionId) {
					registerBackgroundClient(taskId, "chain", currentHandle.startedResult, currentHandle.client);
				}
				persistBackgroundState(
					pi,
					toBackgroundState(
						taskId,
						"chain",
						"background",
						agentScope,
						projectAgentsDir,
						[...results],
						"running",
						startedAt,
					),
				);
			} finally {
				if (currentHandle.startedResult.sessionId) {
					unregisterBackgroundClient(taskId, currentHandle.startedResult.sessionId);
				}
			}
		}
		const finalStatus = aggregateBackgroundStatus(results);
		persistBackgroundState(
			pi,
			toBackgroundState(
				taskId,
				"chain",
				"background",
				agentScope,
				projectAgentsDir,
				[...results],
				finalStatus,
				startedAt,
			),
		);
		if (notifyMode === "final") {
			sendBackgroundAggregateNotification(pi, "chain", results, finalStatus, startedAt, params.taskSummary, taskId);
		}
	})();

	return toBackgroundState(
		taskId,
		"chain",
		"background",
		agentScope,
		projectAgentsDir,
		[...results],
		"running",
		startedAt,
	);
}

const TaskItem = Type.Object({
	agent: Type.String({ description: "Name of the agent to invoke" }),
	task: Type.String({ description: "Task to delegate to the agent" }),
	cwd: Type.Optional(Type.String({ description: "Working directory for the agent process" })),
});

const ChainItem = Type.Object({
	agent: Type.String({ description: "Name of the agent to invoke" }),
	task: Type.String({ description: "Task with optional {previous} placeholder for prior output" }),
	cwd: Type.Optional(Type.String({ description: "Working directory for the agent process" })),
});

const AgentScopeSchema = StringEnum(["user", "project", "both"] as const, {
	description: 'Which agent directories to use. Default: "user". Use "both" to include project-local agents.',
	default: "user",
});
const ThinkingLevelSchema = StringEnum(["off", "minimal", "low", "medium", "high", "xhigh"] as const, {
	description: "Optional thinking level override for the subagent model.",
});
const BackgroundNotifyModeSchema = StringEnum(["final", "each"] as const, {
	description:
		'Background notification mode. Use "final" to notify once after all work completes, or "each" to notify for each completed task/step.',
	default: "final",
});
const TaskRunKindSchema = StringEnum(["background", "foreground"] as const, {
	description: 'Filter by run kind. Use "background" or "foreground".',
});
const TaskModeSchema = StringEnum(["single", "parallel", "chain"] as const, {
	description: 'Filter by task mode. Use "single", "parallel", or "chain".',
});
const TaskStatusSchema = StringEnum(["running", "completed", "failed"] as const, {
	description: 'Filter by task status. Use "running", "completed", or "failed".',
});
const TaskIdFilterSchema = Type.Union(
	[
		Type.String({ description: "Filter by taskId. Supports partial matching such as 1234 -> 123456789." }),
		Type.Array(Type.String(), {
			description: "Filter by multiple taskId fragments. Matching tasks are merged and deduplicated.",
		}),
	],
	{ description: "Filter by taskId fragment or a list of fragments." },
);

const SubagentParams = Type.Object({
	agent: Type.Optional(Type.String({ description: "Name of the agent to invoke (for single mode)" })),
	task: Type.Optional(Type.String({ description: "Task to delegate (for single mode)" })),
	taskSummary: Type.Optional(
		Type.String({ description: "Optional short summary used for saved session naming and system notifications." }),
	),
	tasks: Type.Optional(Type.Array(TaskItem, { description: "Array of {agent, task} for parallel execution" })),
	chain: Type.Optional(Type.Array(ChainItem, { description: "Array of {agent, task} for sequential execution" })),
	agentScope: Type.Optional(AgentScopeSchema),
	sessionId: Type.Optional(
		Type.String({
			description:
				"Optional previously saved subagent session to continue. When set, do not pass cwd in single mode or per-task/per-step cwd in parallel/chain.",
		}),
	),
	model: Type.Optional(
		Type.String({
			description:
				'Optional model override. Use "current" to inherit the current session model, or "provider/modelId" to choose a specific model from models.json or built-ins.',
		}),
	),
	thinkingLevel: Type.Optional(ThinkingLevelSchema),
	runInBackground: Type.Optional(
		Type.Boolean({
			description:
				"If true, start the subagent in the background and return immediately. Defaults to true. Set false to force foreground mode. Supported for single, parallel, and chain modes.",
			default: true,
		}),
	),
	backgroundNotifyMode: Type.Optional(BackgroundNotifyModeSchema),
	saveSession: Type.Optional(
		Type.Boolean({
			description:
				"If true, allow the subagent to save a normal Pi session in the current directory's session store and auto-name it.",
		}),
	),
	confirmProjectAgents: Type.Optional(
		Type.Boolean({ description: "Prompt before running project-local agents. Default: true.", default: true }),
	),
	cwd: Type.Optional(Type.String({ description: "Working directory for the agent process (single mode)" })),
});

export default function (pi: ExtensionAPI) {
	pi.registerMessageRenderer(BACKGROUND_NOTIFICATION_ENTRY, (message, _options, theme) => {
		const content =
			typeof message.content === "string"
				? message.content
				: message.content
						.filter((part) => part.type === "text")
						.map((part) => part.text)
						.join("\n");
		return new Text(theme.fg("success", content), 0, 0);
	});

	pi.registerTool({
		name: "get_subagent_result",
		label: "Get Subagent Result",
		description: "Get the result of a saved or background subagent by sessionId",
		parameters: Type.Object({
			sessionId: Type.String({ description: "Saved subagent session ID to inspect" }),
		}),
		execute: async (_toolCallId, params, _signal, _onUpdate, ctx) => {
			const backgroundState = readBackgroundState(ctx, params.sessionId);
			if (!backgroundState) {
				const latestResult = await loadResultFromSession(params.sessionId, ctx.cwd);
				return {
					content: [
						{ type: "text", text: `${getResultOutput(latestResult)}${formatSessionFooter(latestResult)}` },
					],
					details: {
						mode: "single",
						agentScope: "user",
						projectAgentsDir: null,
						results: [latestResult],
						backgroundStatus: isFailedResult(latestResult) ? "failed" : "completed",
					},
					isError: isFailedResult(latestResult),
				};
			}

			const resolvedState = await resolveReadableBackgroundState(pi, backgroundState, ctx.cwd);
			return {
				content: [
					{
						type: "text",
						text: formatAggregateResultText(resolvedState.mode, resolvedState.results, resolvedState.status),
					},
				],
				details: {
					mode: resolvedState.mode,
					agentScope: resolvedState.agentScope,
					projectAgentsDir: resolvedState.projectAgentsDir,
					results: resolvedState.results,
					backgroundStatus: resolvedState.status,
					startedAt: resolvedState.startedAt,
					completedAt: resolvedState.completedAt,
				},
				isError: resolvedState.status === "failed",
			};
		},
	});

	pi.registerTool({
		name: "list_subagent_tasks",
		label: "List Subagent Tasks",
		description: "List recorded subagent tasks, including foreground/background and running/completed/failed states.",
		parameters: Type.Object({
			runKind: Type.Optional(TaskRunKindSchema),
			mode: Type.Optional(TaskModeSchema),
			status: Type.Optional(TaskStatusSchema),
			taskId: Type.Optional(TaskIdFilterSchema),
			taskSummary: Type.Optional(Type.String({ description: "Filter by task summary substring." })),
		}),
		execute: async (_toolCallId, params, _signal, _onUpdate, ctx) => {
			const recordedStates = listRecordedTaskStates(ctx);
			const refreshedStates = await Promise.all(
				recordedStates.map((state) =>
					state.runKind === "background" && state.status === "running"
						? resolveReadableBackgroundState(pi, state, ctx.cwd)
						: state,
				),
			);
			const states = refreshedStates.filter((state) => {
				const summaryText = getTaskSummaryText(state);
				if (params.runKind && state.runKind !== params.runKind) return false;
				if (params.mode && state.mode !== params.mode) return false;
				if (params.status && state.status !== params.status) return false;
				if (!matchesTaskIdFilter(state.taskId, params.taskId)) return false;
				if (!matchesTaskSummaryFilter(summaryText, params.taskSummary)) return false;
				return true;
			});
			const text = states.length > 0 ? states.map(formatTaskList).join("\n\n") : "No matching subagent tasks.";
			return {
				content: [{ type: "text", text }],
				details: {
					tasks: states.map((state) => ({
						taskId: state.taskId,
						taskSummary: getTaskSummaryText(state),
						runKind: state.runKind,
						mode: state.mode,
						status: state.status,
						startedAt: state.startedAt,
						completedAt: state.completedAt,
						agentScope: state.agentScope,
						projectAgentsDir: state.projectAgentsDir,
						results: state.results.map((result) => ({
							agent: result.agent,
							step: result.step,
							task: result.task,
							taskSummary: result.taskSummary,
							sessionId: result.sessionId,
							sessionName: result.sessionName,
							sessionFile: result.sessionFile,
							status: result.exitCode === -1 ? "running" : isFailedResult(result) ? "failed" : "completed",
						})),
					})),
				},
			};
		},
	});

	pi.registerTool({
		name: "list_subagent_models",
		label: "List Subagent Models",
		description: "List models available to subagents from the current registry, including models.json entries",
		promptSnippet: "Inspect available subagent models before choosing an override model.",
		promptGuidelines: [
			"Use list_subagent_models when you need to inspect available subagent models from the current registry or models.json before overriding a subagent model.",
		],
		parameters: Type.Object({
			availableOnly: Type.Optional(
				Type.Boolean({ description: "If true, only include models that currently have configured auth." }),
			),
		}),
		execute: async (_toolCallId, params, _signal, _onUpdate, ctx) => {
			const models = params.availableOnly === true ? ctx.modelRegistry.getAvailable() : ctx.modelRegistry.getAll();
			const lines = models.map((model) => {
				const current =
					ctx.model && ctx.model.provider === model.provider && ctx.model.id === model.id ? " [current]" : "";
				return `- ${model.provider}/${model.id}${current}`;
			});
			return {
				content: [{ type: "text", text: lines.length > 0 ? lines.join("\n") : "No models available." }],
				details: {
					models: models.map((model) => ({ provider: model.provider, id: model.id, name: model.name })),
				},
			};
		},
	});

	pi.registerTool({
		name: "subagent",
		label: "Subagent",
		description: [
			"Delegate tasks to specialized subagents with isolated context.",
			"Modes: single (agent + task), parallel (tasks array), chain (sequential with {previous} placeholder).",
			'Default agent scope is "user" (from ~/.pi/agent/agents).',
			'To enable project-local agents in .pi/agents, set agentScope: "both" (or "project").',
			'Prefer the model defined by the subagent itself. Override only when needed with model="current" or model="provider/modelId", optionally set thinkingLevel, and use sessionId to continue a saved subagent session.',
			"Background runs are enabled by default for single, parallel, and chain modes. Use runInBackground=false to force foreground mode. Notification granularity is controlled by backgroundNotifyMode.",
		].join(" "),
		promptSnippet: "Delegate tasks to specialized agents with isolated context windows.",
		promptGuidelines: [
			"Use subagent when you want isolated context, parallel delegation, or chained handoffs between specialist agents.",
			"Background mode is enabled by default. Prefer leaving it on when the parent agent can keep working while subagents continue asynchronously.",
			'Prefer the model defined by the subagent itself. If that model is unavailable or unsuitable, use list_subagent_models and then override with model="current" or model="provider/modelId".',
			"Choose override models based on task intensity and speed needs. For harder reasoning, prefer a stronger model such as gpt-5.5. For faster lightweight delegation, prefer a cheaper/faster model such as gpt-5.3-codex.",
			"Use thinkingLevel to match task difficulty: lower for quick lightweight work, higher for deep reasoning.",
			"Use sessionId to continue a previously saved subagent session. When sessionId is set, do not pass cwd or per-task/per-step cwd values.",
			'For background runs, use backgroundNotifyMode="final" for one summary notification or "each" for per-task/per-step notifications. Set runInBackground=false only when you explicitly need foreground blocking behavior.',
		],
		parameters: SubagentParams,

		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const agentScope: AgentScope = params.agentScope ?? "user";
			const discovery = discoverAgents(ctx.cwd, agentScope);
			const requestedModel =
				typeof params.model === "string"
					? {
							...parseRequestedModel(params.model, {
								model: ctx.model ? { provider: ctx.model.provider, id: ctx.model.id } : undefined,
								modelRegistry: ctx.modelRegistry,
							}),
							thinkingLevel: params.thinkingLevel,
						}
					: undefined;
			const saveSession = params.saveSession === true;
			const runInBackground = params.runInBackground !== false;
			const backgroundNotifyMode: BackgroundNotifyMode = params.backgroundNotifyMode ?? "final";
			const sessionId = typeof params.sessionId === "string" ? params.sessionId.trim() : undefined;
			const backgroundContinuationState = sessionId ? readBackgroundState(ctx, sessionId) : undefined;
			const shouldSteerRunningBackground =
				backgroundContinuationState?.runKind === "background" && backgroundContinuationState.status === "running";
			const continuedSession =
				sessionId && !shouldSteerRunningBackground ? await resolveContinuedSession(sessionId, ctx.cwd) : undefined;
			const agents = discovery.agents;
			const confirmProjectAgents = params.confirmProjectAgents ?? true;

			const hasChain = (params.chain?.length ?? 0) > 0;
			const hasTasks = (params.tasks?.length ?? 0) > 0;
			const hasSingle = Boolean(params.agent && params.task);
			const modeCount = Number(hasChain) + Number(hasTasks) + Number(hasSingle);

			const makeDetails =
				(mode: "single" | "parallel" | "chain") =>
				(results: SingleResult[]): SubagentDetails => ({
					mode,
					agentScope,
					projectAgentsDir: discovery.projectAgentsDir,
					results,
				});

			if (modeCount !== 1) {
				const available = agents.map((a) => `${a.name} (${a.source})`).join(", ") || "none";
				return {
					content: [
						{
							type: "text",
							text: `Invalid parameters. Provide exactly one mode.\nAvailable agents: ${available}`,
						},
					],
					details: makeDetails("single")([]),
				};
			}

			if (sessionId) {
				if (params.cwd) {
					throw new Error(
						"sessionId cannot be combined with cwd in single mode. Continue the saved session without passing cwd.",
					);
				}
				if (params.tasks?.some((task) => task.cwd)) {
					throw new Error(
						"sessionId cannot be combined with tasks[].cwd. Continue the saved session without per-task cwd.",
					);
				}
				if (params.chain?.some((step) => step.cwd)) {
					throw new Error(
						"sessionId cannot be combined with chain[].cwd. Continue the saved session without per-step cwd.",
					);
				}
				if (shouldSteerRunningBackground && !hasSingle) {
					throw new Error(
						"Running background session continuation currently supports only single mode { agent, task }.",
					);
				}
			}

			if ((agentScope === "project" || agentScope === "both") && confirmProjectAgents && ctx.hasUI) {
				const requestedAgentNames = new Set<string>();
				if (params.chain) for (const step of params.chain) requestedAgentNames.add(step.agent);
				if (params.tasks) for (const t of params.tasks) requestedAgentNames.add(t.agent);
				if (params.agent) requestedAgentNames.add(params.agent);

				const projectAgentsRequested = Array.from(requestedAgentNames)
					.map((name) => agents.find((a) => a.name === name))
					.filter((a): a is AgentConfig => a?.source === "project");

				if (projectAgentsRequested.length > 0) {
					const names = projectAgentsRequested.map((a) => a.name).join(", ");
					const dir = discovery.projectAgentsDir ?? "(unknown)";
					const ok = await ctx.ui.confirm(
						"Run project-local agents?",
						`Agents: ${names}\nSource: ${dir}\n\nProject agents are repo-controlled. Only continue for trusted repositories.`,
					);
					if (!ok)
						return {
							content: [{ type: "text", text: "Canceled: project-local agents not approved." }],
							details: makeDetails(hasChain ? "chain" : hasTasks ? "parallel" : "single")([]),
						};
				}
			}

			if (params.chain && params.chain.length > 0) {
				if (runInBackground) {
					const backgroundState = await startChainAgentsInBackground(
						pi,
						agentScope,
						discovery.projectAgentsDir,
						backgroundNotifyMode,
						{
							defaultCwd: ctx.cwd,
							agents,
							chain: params.chain,
							taskSummary: params.taskSummary,
							continuedSession,
							requestedModel,
						},
					);
					return {
						content: [{ type: "text", text: formatBackgroundStartText(backgroundState) }],
						details: {
							mode: "chain",
							agentScope,
							projectAgentsDir: discovery.projectAgentsDir,
							results: backgroundState.results,
							backgroundStatus: backgroundState.status,
							startedAt: backgroundState.startedAt,
							completedAt: backgroundState.completedAt,
						},
					};
				}
				const results: SingleResult[] = [];
				let previousOutput = "";

				for (let i = 0; i < params.chain.length; i++) {
					const step = params.chain[i];
					const taskWithContext = step.task.replace(/\{previous\}/g, previousOutput);

					// Create update callback that includes all previous results
					const chainUpdate: OnUpdateCallback | undefined = onUpdate
						? (partial) => {
								// Combine completed results with current streaming result
								const currentResult = partial.details?.results[0];
								if (currentResult) {
									const allResults = [...results, currentResult];
									onUpdate({
										content: partial.content,
										details: makeDetails("chain")(allResults),
									});
								}
							}
						: undefined;

					const result = await runSingleAgent({
						defaultCwd: ctx.cwd,
						agents,
						agentName: step.agent,
						task: taskWithContext,
						taskSummary: params.taskSummary,
						cwd: step.cwd,
						continuedSession,
						step: i + 1,
						signal,
						onUpdate: chainUpdate,
						makeDetails: makeDetails("chain"),
						requestedModel,
						saveSession,
					});
					results.push(result);

					const isError = isFailedResult(result);
					if (isError) {
						persistForegroundTaskState(
							pi,
							"chain",
							agentScope,
							discovery.projectAgentsDir,
							[...results],
							"failed",
							new Date().toISOString(),
						);
						const errorMsg = getResultOutput(result);
						return {
							content: [
								{
									type: "text",
									text: `Chain stopped at step ${i + 1} (${step.agent}): ${errorMsg}${formatSessionFooter(result)}`,
								},
							],
							details: makeDetails("chain")(results),
							isError: true,
						};
					}
					previousOutput = getFinalOutput(result.messages);
				}
				const finalResult = results[results.length - 1];
				persistForegroundTaskState(
					pi,
					"chain",
					agentScope,
					discovery.projectAgentsDir,
					[...results],
					"completed",
					new Date().toISOString(),
				);
				return {
					content: [
						{
							type: "text",
							text: `${getFinalOutput(finalResult.messages) || "(no output)"}${formatSessionFooter(finalResult)}`,
						},
					],
					details: makeDetails("chain")(results),
				};
			}

			if (params.tasks && params.tasks.length > 0) {
				if (params.tasks.length > MAX_PARALLEL_TASKS)
					return {
						content: [
							{
								type: "text",
								text: `Too many parallel tasks (${params.tasks.length}). Max is ${MAX_PARALLEL_TASKS}.`,
							},
						],
						details: makeDetails("parallel")([]),
					};

				if (runInBackground) {
					const backgroundState = await startParallelAgentsInBackground(
						pi,
						agentScope,
						discovery.projectAgentsDir,
						backgroundNotifyMode,
						{
							defaultCwd: ctx.cwd,
							agents,
							tasks: params.tasks,
							taskSummary: params.taskSummary,
							continuedSession,
							requestedModel,
						},
					);
					return {
						content: [{ type: "text", text: formatBackgroundStartText(backgroundState) }],
						details: {
							mode: "parallel",
							agentScope,
							projectAgentsDir: discovery.projectAgentsDir,
							results: backgroundState.results,
							backgroundStatus: backgroundState.status,
							startedAt: backgroundState.startedAt,
							completedAt: backgroundState.completedAt,
						},
					};
				}

				// Track all results for streaming updates
				const allResults: SingleResult[] = new Array(params.tasks.length);

				// Initialize placeholder results
				for (let i = 0; i < params.tasks.length; i++) {
					allResults[i] = {
						agent: params.tasks[i].agent,
						agentSource: "unknown",
						task: params.tasks[i].task,
						exitCode: -1, // -1 = still running
						messages: [],
						stderr: "",
						usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 },
					};
				}

				const emitParallelUpdate = () => {
					if (onUpdate) {
						const running = allResults.filter((r) => r.exitCode === -1).length;
						const done = allResults.filter((r) => r.exitCode !== -1).length;
						onUpdate({
							content: [
								{ type: "text", text: `Parallel: ${done}/${allResults.length} done, ${running} running...` },
							],
							details: makeDetails("parallel")([...allResults]),
						});
					}
				};

				const results = await mapWithConcurrencyLimit(params.tasks, MAX_CONCURRENCY, async (t, index) => {
					const result = await runSingleAgent({
						defaultCwd: ctx.cwd,
						agents,
						agentName: t.agent,
						task: t.task,
						taskSummary: params.taskSummary,
						cwd: t.cwd,
						continuedSession,
						step: undefined,
						signal,
						onUpdate: (partial) => {
							if (partial.details?.results[0]) {
								allResults[index] = partial.details.results[0];
								emitParallelUpdate();
							}
						},
						makeDetails: makeDetails("parallel"),
						requestedModel,
						saveSession,
					});
					allResults[index] = result;
					emitParallelUpdate();
					return result;
				});

				persistForegroundTaskState(
					pi,
					"parallel",
					agentScope,
					discovery.projectAgentsDir,
					results,
					results.some(isFailedResult) ? "failed" : "completed",
					new Date().toISOString(),
				);
				const successCount = results.filter((r) => !isFailedResult(r)).length;
				const summaries = results.map((r) => {
					const output = truncateParallelOutput(getResultOutput(r));
					const status = isFailedResult(r)
						? `failed${r.stopReason && r.stopReason !== "end" ? ` (${r.stopReason})` : ""}`
						: "completed";
					return `### [${r.agent}] ${status}\n\n${output}${formatSessionFooter(r)}`;
				});
				return {
					content: [
						{
							type: "text",
							text: `Parallel: ${successCount}/${results.length} succeeded\n\n${summaries.join("\n\n---\n\n")}`,
						},
					],
					details: makeDetails("parallel")(results),
				};
			}

			if (params.agent && params.task) {
				if (shouldSteerRunningBackground && sessionId && backgroundContinuationState) {
					appendBackgroundDebug(pi, "running-background-continuation-request", {
						taskId: backgroundContinuationState.taskId,
						sessionId,
						task: params.task,
					});
					const steerClient = getSteerClientForBackgroundTask(backgroundContinuationState, sessionId);
					if (!steerClient) {
						throw new Error(`Running background session ${sessionId} is not attached to a live RPC controller.`);
					}
					incrementPendingSteer(backgroundContinuationState, sessionId);
					appendBackgroundDebug(pi, "running-background-continuation-steer-before", {
						taskId: backgroundContinuationState.taskId,
						sessionId,
					});
					await steerClient.steer(`Task: ${params.task}`);
					appendBackgroundDebug(pi, "running-background-continuation-steer-after", {
						taskId: backgroundContinuationState.taskId,
						sessionId,
					});
					return {
						content: [
							{
								type: "text",
								text: `Steering message sent to running background subagent.${formatAggregateSessionFooter(backgroundContinuationState.results)}`,
							},
						],
						details: {
							mode: backgroundContinuationState.mode,
							agentScope: backgroundContinuationState.agentScope,
							projectAgentsDir: backgroundContinuationState.projectAgentsDir,
							results: backgroundContinuationState.results,
							backgroundStatus: backgroundContinuationState.status,
							startedAt: backgroundContinuationState.startedAt,
							completedAt: backgroundContinuationState.completedAt,
						},
					};
				}
				if (runInBackground) {
					const backgroundState = await startSingleAgentInBackground(pi, agentScope, discovery.projectAgentsDir, {
						defaultCwd: ctx.cwd,
						agents,
						agentName: params.agent,
						task: params.task,
						taskSummary: params.taskSummary,
						cwd: params.cwd,
						continuedSession,
						step: undefined,
						signal: undefined,
						onUpdate: undefined,
						makeDetails: makeDetails("single"),
						requestedModel,
						saveSession: true,
					});
					return {
						content: [{ type: "text", text: formatBackgroundStartText(backgroundState) }],
						details: {
							mode: "single",
							agentScope,
							projectAgentsDir: discovery.projectAgentsDir,
							results: backgroundState.results,
							backgroundStatus: backgroundState.status,
							startedAt: backgroundState.startedAt,
							completedAt: backgroundState.completedAt,
						},
					};
				}

				const result = await runSingleAgent({
					defaultCwd: ctx.cwd,
					agents,
					agentName: params.agent,
					task: params.task,
					taskSummary: params.taskSummary,
					cwd: params.cwd,
					continuedSession,
					step: undefined,
					signal,
					onUpdate,
					makeDetails: makeDetails("single"),
					requestedModel,
					saveSession,
				});
				const isError = isFailedResult(result);
				if (isError) {
					persistForegroundTaskState(
						pi,
						"single",
						agentScope,
						discovery.projectAgentsDir,
						[result],
						"failed",
						new Date().toISOString(),
					);
					const errorMsg = getResultOutput(result);
					return {
						content: [
							{
								type: "text",
								text: `Agent ${result.stopReason || "failed"}: ${errorMsg}${formatSessionFooter(result)}`,
							},
						],
						details: makeDetails("single")([result]),
						isError: true,
					};
				}
				persistForegroundTaskState(
					pi,
					"single",
					agentScope,
					discovery.projectAgentsDir,
					[result],
					"completed",
					new Date().toISOString(),
				);
				return {
					content: [
						{
							type: "text",
							text: `${getFinalOutput(result.messages) || "(no output)"}${formatSessionFooter(result)}`,
						},
					],
					details: makeDetails("single")([result]),
				};
			}

			const available = agents.map((a) => `${a.name} (${a.source})`).join(", ") || "none";
			return {
				content: [{ type: "text", text: `Invalid parameters. Available agents: ${available}` }],
				details: makeDetails("single")([]),
			};
		},

		renderCall(args, theme, _context) {
			const scope: AgentScope = args.agentScope ?? "user";
			if (args.chain && args.chain.length > 0) {
				let text =
					theme.fg("toolTitle", theme.bold("subagent ")) +
					theme.fg("accent", `chain (${args.chain.length} steps)`) +
					theme.fg("muted", ` [${scope}]`);
				for (let i = 0; i < Math.min(args.chain.length, 3); i++) {
					const step = args.chain[i];
					// Clean up {previous} placeholder for display
					const cleanTask = step.task.replace(/\{previous\}/g, "").trim();
					const preview = cleanTask.length > 40 ? `${cleanTask.slice(0, 40)}...` : cleanTask;
					text +=
						"\n  " +
						theme.fg("muted", `${i + 1}.`) +
						" " +
						theme.fg("accent", step.agent) +
						theme.fg("dim", ` ${preview}`);
				}
				if (args.chain.length > 3) text += `\n  ${theme.fg("muted", `... +${args.chain.length - 3} more`)}`;
				return new Text(text, 0, 0);
			}
			if (args.tasks && args.tasks.length > 0) {
				let text =
					theme.fg("toolTitle", theme.bold("subagent ")) +
					theme.fg("accent", `parallel (${args.tasks.length} tasks)`) +
					theme.fg("muted", ` [${scope}]`);
				for (const t of args.tasks.slice(0, 3)) {
					const preview = t.task.length > 40 ? `${t.task.slice(0, 40)}...` : t.task;
					text += `\n  ${theme.fg("accent", t.agent)}${theme.fg("dim", ` ${preview}`)}`;
				}
				if (args.tasks.length > 3) text += `\n  ${theme.fg("muted", `... +${args.tasks.length - 3} more`)}`;
				return new Text(text, 0, 0);
			}
			const agentName = args.agent || "...";
			const preview = args.task ? (args.task.length > 60 ? `${args.task.slice(0, 60)}...` : args.task) : "...";
			let text =
				theme.fg("toolTitle", theme.bold("subagent ")) +
				theme.fg("accent", agentName) +
				theme.fg("muted", ` [${scope}]`);
			text += `\n  ${theme.fg("dim", preview)}`;
			return new Text(text, 0, 0);
		},

		renderResult(result, { expanded }, theme, _context) {
			const details = result.details as SubagentDetails | undefined;
			if (!details || details.results.length === 0) {
				const text = result.content[0];
				return new Text(text?.type === "text" ? text.text : "(no output)", 0, 0);
			}

			const mdTheme = getMarkdownTheme();

			const renderDisplayItems = (items: DisplayItem[], limit?: number) => {
				const toShow = limit ? items.slice(-limit) : items;
				const skipped = limit && items.length > limit ? items.length - limit : 0;
				let text = "";
				if (skipped > 0) text += theme.fg("muted", `... ${skipped} earlier items\n`);
				for (const item of toShow) {
					if (item.type === "text") {
						const preview = expanded ? item.text : item.text.split("\n").slice(0, 3).join("\n");
						text += `${theme.fg("toolOutput", preview)}\n`;
					} else {
						text += `${theme.fg("muted", "→ ") + formatToolCall(item.name, item.args, theme.fg.bind(theme))}\n`;
					}
				}
				return text.trimEnd();
			};

			if (details.mode === "single" && details.results.length === 1) {
				const r = details.results[0];
				const isError = isFailedResult(r);
				const icon = isError ? theme.fg("error", "✗") : theme.fg("success", "✓");
				const displayItems = getDisplayItems(r.messages);
				const finalOutput = getFinalOutput(r.messages);

				if (expanded) {
					const container = new Container();
					let header = `${icon} ${theme.fg("toolTitle", theme.bold(r.agent))}${theme.fg("muted", ` (${r.agentSource})`)}`;
					if (isError && r.stopReason) header += ` ${theme.fg("error", `[${r.stopReason}]`)}`;
					container.addChild(new Text(header, 0, 0));
					if (isError && r.errorMessage)
						container.addChild(new Text(theme.fg("error", `Error: ${r.errorMessage}`), 0, 0));
					container.addChild(new Spacer(1));
					container.addChild(new Text(theme.fg("muted", "─── Task ───"), 0, 0));
					container.addChild(new Text(theme.fg("dim", r.task), 0, 0));
					container.addChild(new Spacer(1));
					container.addChild(new Text(theme.fg("muted", "─── Output ───"), 0, 0));
					if (displayItems.length === 0 && !finalOutput) {
						container.addChild(new Text(theme.fg("muted", "(no output)"), 0, 0));
					} else {
						for (const item of displayItems) {
							if (item.type === "toolCall")
								container.addChild(
									new Text(
										theme.fg("muted", "→ ") + formatToolCall(item.name, item.args, theme.fg.bind(theme)),
										0,
										0,
									),
								);
						}
						if (finalOutput) {
							container.addChild(new Spacer(1));
							container.addChild(new Markdown(finalOutput.trim(), 0, 0, mdTheme));
						}
					}
					const usageStr = formatUsageStats(r.usage, r.model);
					if (usageStr) {
						container.addChild(new Spacer(1));
						container.addChild(new Text(theme.fg("dim", usageStr), 0, 0));
					}
					return container;
				}

				let text = `${icon} ${theme.fg("toolTitle", theme.bold(r.agent))}${theme.fg("muted", ` (${r.agentSource})`)}`;
				if (isError && r.stopReason) text += ` ${theme.fg("error", `[${r.stopReason}]`)}`;
				if (isError && r.errorMessage) text += `\n${theme.fg("error", `Error: ${r.errorMessage}`)}`;
				else if (displayItems.length === 0) text += `\n${theme.fg("muted", "(no output)")}`;
				else {
					text += `\n${renderDisplayItems(displayItems, COLLAPSED_ITEM_COUNT)}`;
					if (displayItems.length > COLLAPSED_ITEM_COUNT) text += `\n${theme.fg("muted", "(Ctrl+O to expand)")}`;
				}
				const usageStr = formatUsageStats(r.usage, r.model);
				if (usageStr) text += `\n${theme.fg("dim", usageStr)}`;
				return new Text(text, 0, 0);
			}

			const aggregateUsage = (results: SingleResult[]) => {
				const total = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, turns: 0 };
				for (const r of results) {
					total.input += r.usage.input;
					total.output += r.usage.output;
					total.cacheRead += r.usage.cacheRead;
					total.cacheWrite += r.usage.cacheWrite;
					total.cost += r.usage.cost;
					total.turns += r.usage.turns;
				}
				return total;
			};

			if (details.mode === "chain") {
				const successCount = details.results.filter((r) => r.exitCode === 0).length;
				const icon = successCount === details.results.length ? theme.fg("success", "✓") : theme.fg("error", "✗");

				if (expanded) {
					const container = new Container();
					container.addChild(
						new Text(
							icon +
								" " +
								theme.fg("toolTitle", theme.bold("chain ")) +
								theme.fg("accent", `${successCount}/${details.results.length} steps`),
							0,
							0,
						),
					);

					for (const r of details.results) {
						const rIcon = r.exitCode === 0 ? theme.fg("success", "✓") : theme.fg("error", "✗");
						const displayItems = getDisplayItems(r.messages);
						const finalOutput = getFinalOutput(r.messages);

						container.addChild(new Spacer(1));
						container.addChild(
							new Text(
								`${theme.fg("muted", `─── Step ${r.step}: `) + theme.fg("accent", r.agent)} ${rIcon}`,
								0,
								0,
							),
						);
						container.addChild(new Text(theme.fg("muted", "Task: ") + theme.fg("dim", r.task), 0, 0));

						// Show tool calls
						for (const item of displayItems) {
							if (item.type === "toolCall") {
								container.addChild(
									new Text(
										theme.fg("muted", "→ ") + formatToolCall(item.name, item.args, theme.fg.bind(theme)),
										0,
										0,
									),
								);
							}
						}

						// Show final output as markdown
						if (finalOutput) {
							container.addChild(new Spacer(1));
							container.addChild(new Markdown(finalOutput.trim(), 0, 0, mdTheme));
						}

						const stepUsage = formatUsageStats(r.usage, r.model);
						if (stepUsage) container.addChild(new Text(theme.fg("dim", stepUsage), 0, 0));
					}

					const usageStr = formatUsageStats(aggregateUsage(details.results));
					if (usageStr) {
						container.addChild(new Spacer(1));
						container.addChild(new Text(theme.fg("dim", `Total: ${usageStr}`), 0, 0));
					}
					return container;
				}

				// Collapsed view
				let text =
					icon +
					" " +
					theme.fg("toolTitle", theme.bold("chain ")) +
					theme.fg("accent", `${successCount}/${details.results.length} steps`);
				for (const r of details.results) {
					const rIcon = r.exitCode === 0 ? theme.fg("success", "✓") : theme.fg("error", "✗");
					const displayItems = getDisplayItems(r.messages);
					text += `\n\n${theme.fg("muted", `─── Step ${r.step}: `)}${theme.fg("accent", r.agent)} ${rIcon}`;
					if (displayItems.length === 0) text += `\n${theme.fg("muted", "(no output)")}`;
					else text += `\n${renderDisplayItems(displayItems, 5)}`;
				}
				const usageStr = formatUsageStats(aggregateUsage(details.results));
				if (usageStr) text += `\n\n${theme.fg("dim", `Total: ${usageStr}`)}`;
				text += `\n${theme.fg("muted", "(Ctrl+O to expand)")}`;
				return new Text(text, 0, 0);
			}

			if (details.mode === "parallel") {
				const running = details.results.filter((r) => r.exitCode === -1).length;
				const successCount = details.results.filter((r) => r.exitCode !== -1 && !isFailedResult(r)).length;
				const failCount = details.results.filter((r) => r.exitCode !== -1 && isFailedResult(r)).length;
				const isRunning = running > 0;
				const icon = isRunning
					? theme.fg("warning", "⏳")
					: failCount > 0
						? theme.fg("warning", "◐")
						: theme.fg("success", "✓");
				const status = isRunning
					? `${successCount + failCount}/${details.results.length} done, ${running} running`
					: `${successCount}/${details.results.length} tasks`;

				if (expanded && !isRunning) {
					const container = new Container();
					container.addChild(
						new Text(
							`${icon} ${theme.fg("toolTitle", theme.bold("parallel "))}${theme.fg("accent", status)}`,
							0,
							0,
						),
					);

					for (const r of details.results) {
						const rIcon = isFailedResult(r) ? theme.fg("error", "✗") : theme.fg("success", "✓");
						const displayItems = getDisplayItems(r.messages);
						const finalOutput = getFinalOutput(r.messages);

						container.addChild(new Spacer(1));
						container.addChild(
							new Text(`${theme.fg("muted", "─── ") + theme.fg("accent", r.agent)} ${rIcon}`, 0, 0),
						);
						container.addChild(new Text(theme.fg("muted", "Task: ") + theme.fg("dim", r.task), 0, 0));

						// Show tool calls
						for (const item of displayItems) {
							if (item.type === "toolCall") {
								container.addChild(
									new Text(
										theme.fg("muted", "→ ") + formatToolCall(item.name, item.args, theme.fg.bind(theme)),
										0,
										0,
									),
								);
							}
						}

						// Show final output as markdown
						if (finalOutput) {
							container.addChild(new Spacer(1));
							container.addChild(new Markdown(finalOutput.trim(), 0, 0, mdTheme));
						}

						const taskUsage = formatUsageStats(r.usage, r.model);
						if (taskUsage) container.addChild(new Text(theme.fg("dim", taskUsage), 0, 0));
					}

					const usageStr = formatUsageStats(aggregateUsage(details.results));
					if (usageStr) {
						container.addChild(new Spacer(1));
						container.addChild(new Text(theme.fg("dim", `Total: ${usageStr}`), 0, 0));
					}
					return container;
				}

				// Collapsed view (or still running)
				let text = `${icon} ${theme.fg("toolTitle", theme.bold("parallel "))}${theme.fg("accent", status)}`;
				for (const r of details.results) {
					const rIcon =
						r.exitCode === -1
							? theme.fg("warning", "⏳")
							: isFailedResult(r)
								? theme.fg("error", "✗")
								: theme.fg("success", "✓");
					const displayItems = getDisplayItems(r.messages);
					text += `\n\n${theme.fg("muted", "─── ")}${theme.fg("accent", r.agent)} ${rIcon}`;
					if (displayItems.length === 0)
						text += `\n${theme.fg("muted", r.exitCode === -1 ? "(running...)" : "(no output)")}`;
					else text += `\n${renderDisplayItems(displayItems, 5)}`;
				}
				if (!isRunning) {
					const usageStr = formatUsageStats(aggregateUsage(details.results));
					if (usageStr) text += `\n\n${theme.fg("dim", `Total: ${usageStr}`)}`;
				}
				if (!expanded) text += `\n${theme.fg("muted", "(Ctrl+O to expand)")}`;
				return new Text(text, 0, 0);
			}

			const text = result.content[0];
			return new Text(text?.type === "text" ? text.text : "(no output)", 0, 0);
		},
	});
}
