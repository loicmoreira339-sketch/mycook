/**
 * API-related type definitions
 */

import type { Source, VisionInfo } from './chat';

/** Image data for multimodal requests */
export interface ImageData {
  data: string;  // Base64 encoded image data
  mime_type: string;  // MIME type of the image
}

/** Extra options that can be enabled per request */
export interface ExtraOptions {
  web_search?: boolean;
  // Future extensibility
  // deep_reasoning?: boolean;
  // multimodal?: boolean;
}

export interface SSEEvent {
  type: 'vision' | 'thinking' | 'text' | 'sources' | 'done' | 'session' | 'tool_call' | 'tool_result' | 'trace' | 'skill_load' | 'error';
  content?: string;
  data?: VisionInfo | Source[] | string;
  // Agent-specific fields
  session_id?: string;
  title?: string;
  // Tool call fields
  id?: string;
  name?: string;
  arguments?: Record<string, unknown>;
  iteration?: number;
  action?: string;
  tool_calls?: Array<{ name: string; arguments: Record<string, unknown> }>;
  source?: 'agent' | 'subagent';
  subagent_name?: string;
  // Tool result fields
  success?: boolean;
  result?: unknown;
  error?: string;
  // Timing fields
  thinking_duration_ms?: number;
  answer_duration_ms?: number;
}

export interface ApiError {
  detail: string | Array<{ loc: string[]; msg: string; type: string }>;
  message?: string;
}
