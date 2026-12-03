const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export interface CurrentState {
  flow_count?: number;
  packet_count?: number;
  byte_count?: number;

  unique_sources?: number;
  unique_destinations?: number;
  unique_ports?: number;

  syn_count?: number;
  ack_count?: number;
  rst_count?: number;
  fin_count?: number;
  psh_count?: number;

  mean_flow_duration?: number;
  mean_packets_per_flow?: number;
  mean_bytes_per_flow?: number;

  packets_per_second?: number;
  bytes_per_second?: number;

  mean_ttl?: number;
  std_ttl?: number;

  mean_tcp_window?: number;
  std_tcp_window?: number;

  mean_payload_size?: number;
  std_payload_size?: number;

  mean_iat?: number;
  std_iat?: number;
  max_iat?: number;

  fragment_count?: number;

  [key: string]: unknown;
}

export interface ForecastPoint {
  horizon?: number;
  step?: number;
  timestamp?: number;
  attack_probability?: number;
  probability?: number;
  [key: string]: unknown;
}

export interface RiskAnalysis {
  risk_level?: string;
  peak_probability?: number;
  peak_attack_probability?: number;
  peak_horizon?: number;
  initial_attack_probability?: number;
  final_attack_probability?: number;
  trend?: string;
  elevated_threshold?: number;
  elevated_horizons?: number[];
  [key: string]: unknown;
}

export interface MitreTechnique {
  technique_id?: string;
  id?: string;
  name?: string;
  technique?: string;
  confidence?: number;
  explanation?: string;
  evidence?: unknown;
  [key: string]: unknown;
}

export interface Counterfactual {
  intervention?: string;
  intervention_type?: string;
  action?: string;

  risk_reduction?: number;
  operational_cost?: number;
  service_disruption_cost?: number;
  defense_score?: number;

  graph_surface_reduction?: number;
  path_reduction?: number;

  edges_removed?: number;
  affected_paths?: number;

  target?: string;

  [key: string]: unknown;
}

export interface Decision {
  intervention?: string;
  action?: string;
  recommended_intervention?: string;
  target?: string;
  defense_score?: number;
  rationale?: string;

  [key: string]: unknown;
}

export interface GraphTopologyNode {
  id: string | number;
  label?: string;
  type?: string;
  position?: {
    x: number;
    y: number;
  };
  data?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface GraphTopologyEdge {
  id?: string;
  source: string | number;
  target: string | number;
  label?: string;
  type?: string;
  animated?: boolean;
  data?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface GraphData {
  available?: boolean;

  timestamp?: number;

  nodes?: number | GraphTopologyNode[];
  edges?: number | GraphTopologyEdge[];

  node_count?: number;
  edge_count?: number;

  attack_surface_score?: number;
  unique_sources?: number;
  unique_destinations?: number;
  unique_services?: number;

  topology?: {
    nodes?: GraphTopologyNode[];
    edges?: GraphTopologyEdge[];
  };

  [key: string]: unknown;
}

export interface Explanation {
  summary?: string;
  uncertainties?: string[];
  [key: string]: unknown;
}

export interface SocAnalysis {
  timestamp?: number;

  status?: string;

  current_state?: CurrentState;

  graph?: GraphData;

  forecast?: {
    trajectory?: ForecastPoint[];
    [key: string]: unknown;
  };

  trajectory?: ForecastPoint[];

  risk?: RiskAnalysis;

  decision?: Decision;

  counterfactuals?: Counterfactual[];

  mitre?: {
    techniques?: MitreTechnique[];
    [key: string]: unknown;
  };

  mitre_techniques?: MitreTechnique[];

  explanation?: Explanation;

  uncertainties?: string[];

  [key: string]: unknown;
}

export interface IncidentSummary {
  incident_id: string;
  timestamp?: number;
  status?: string;
  risk_level?: string;
  peak_attack_probability?: number;
  peak_horizon?: number;
  attack_category?: string;
  recommended_intervention?: Record<string, unknown>;
  mitre_techniques?: MitreTechnique[];
  uncertainties?: string[];
  created_at?: string;
  updated_at?: string;
  [key: string]: unknown;
}

async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;

    try {
      const body = await response.json();

      if (typeof body?.detail === "string") {
        message = body.detail;
      } else if (body?.detail?.error) {
        message = body.detail.error;
      }
    } catch {
      // Keep default error.
    }

    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

export async function analyzeSoc(
  timestamp: number,
): Promise<SocAnalysis> {
  return request<SocAnalysis>("/api/soc/analyze", {
    method: "POST",
    body: JSON.stringify({
      timestamp,
    }),
  });
}

export async function createIncident(
  timestamp: number,
): Promise<IncidentSummary> {
  return request<IncidentSummary>("/api/incidents", {
    method: "POST",
    body: JSON.stringify({
      timestamp,
    }),
  });
}

export async function listIncidents(
  signal?: AbortSignal,
): Promise<IncidentSummary[]> {
  return request<IncidentSummary[]>("/api/incidents", { signal });
}

export async function getIncident(
  incidentId: string,
): Promise<Record<string, unknown>> {
  return request<Record<string, unknown>>(
    `/api/incidents/${encodeURIComponent(incidentId)}`,
  );
}

export async function updateIncidentStatus(
  incidentId: string,
  status: string,
): Promise<Record<string, unknown>> {
  return request<Record<string, unknown>>(
    `/api/incidents/${encodeURIComponent(incidentId)}/status`,
    {
      method: "PATCH",
      body: JSON.stringify({
        status,
      }),
    },
  );
}

export async function checkBackend(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/docs`, {
      method: "GET",
    });

    return response.ok;
  } catch {
    return false;
  }
}