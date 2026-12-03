import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  ChevronDown,
  Crosshair,
  GitBranch,
  LayoutDashboard,
  Network,
  Radar,
  Settings,
  Shield,
  Target,
  Terminal,
  Zap,
} from "lucide-react";

import {
  analyzeSoc,
  createIncident,
  getIncident,
  listIncidents,
  updateIncidentStatus,
  type ForecastPoint,
  type SocAnalysis,
} from "./api";

import "./App.css";

type Page =
  | "overview"
  | "incidents"
  | "forecast"
  | "network"
  | "counterfactuals"
  | "mitre"
  | "system";

const LIFECYCLE_STAGES = [
  "DETECTED",
  "ASSESSED",
  "FORECASTED",
  "SIMULATED",
  "RECOMMENDED",
] as const;

const navigation: {
  id: Page;
  label: string;
  icon: typeof LayoutDashboard;
}[] = [
  {
    id: "overview",
    label: "Overview",
    icon: LayoutDashboard,
  },
  {
    id: "incidents",
    label: "Incidents",
    icon: AlertTriangle,
  },
  {
    id: "forecast",
    label: "Forecast",
    icon: Radar,
  },
  {
    id: "network",
    label: "Network",
    icon: Network,
  },
  {
    id: "counterfactuals",
    label: "Counterfactuals",
    icon: GitBranch,
  },
  {
    id: "mitre",
    label: "MITRE ATT&CK",
    icon: Target,
  },
  {
    id: "system",
    label: "System Status",
    icon: Settings,
  },
];

function App() {
  const [page, setPage] =
    useState<Page>("overview");

  const [darkMode, setDarkMode] =
    useState(true);

  const [timestamp, setTimestamp] =
    useState("1499431310.0");

  const [analysis, setAnalysis] =
    useState<SocAnalysis | null>(null);

  const [loading, setLoading] =
    useState(false);

  const [error, setError] =
    useState<string | null>(null);

  const currentPage =
    navigation.find(
      (item) => item.id === page,
    ) ?? navigation[0];

  async function handleAnalyze() {
    const numericTimestamp =
      Number(timestamp);

    if (
      !Number.isFinite(
        numericTimestamp,
      )
    ) {
      setError(
        "Please enter a valid numeric timestamp.",
      );
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const result =
        await analyzeSoc(
          numericTimestamp,
        );

      setAnalysis(result);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to ThreatMind backend.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div
      className={
        darkMode
          ? "app dark"
          : "app light"
      }
    >
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit
              size={23}
              strokeWidth={2.2}
            />
          </div>

          <div className="brand-copy">
            <div className="brand-name">
              THREATMIND
            </div>

            <div className="brand-subtitle">
              Predictive SOC
            </div>
          </div>
        </div>

        <div className="sidebar-section">
          <div className="sidebar-label">
            OPERATIONS
          </div>

          <nav className="navigation">
            {navigation.map(
              (item) => {
                const Icon =
                  item.icon;

                const active =
                  page === item.id;

                return (
                  <button
                    key={item.id}
                    className={`nav-item ${
                      active
                        ? "active"
                        : ""
                    }`}
                    onClick={() =>
                      setPage(
                        item.id,
                      )
                    }
                  >
                    <Icon
                      size={18}
                      strokeWidth={1.9}
                    />

                    <span>
                      {item.label}
                    </span>

                    {active && (
                      <span className="active-indicator" />
                    )}
                  </button>
                );
              },
            )}
          </nav>
        </div>

        <div className="sidebar-bottom">
          <div className="pipeline-mini">
            <div className="pipeline-title">
              THREATMIND ENGINE
            </div>

            <div className="pipeline-item">
              <span className="pipeline-dot observe" />
              Observe
            </div>

            <div className="pipeline-item">
              <span className="pipeline-dot predict" />
              Predict
            </div>

            <div className="pipeline-item">
              <span className="pipeline-dot simulate" />
              Simulate
            </div>

            <div className="pipeline-item">
              <span className="pipeline-dot recommend" />
              Recommend
            </div>
          </div>

          <div className="connection-status">
            <span className="connection-dot" />

            <span>
              Backend
            </span>

            <strong>
              {loading
                ? "Analyzing"
                : "Connected"}
            </strong>
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="page-heading">
            <div className="breadcrumb">
              THREATMIND{" "}
              <span>/</span>{" "}
              SOC
            </div>

            <h1>
              {currentPage.label}
            </h1>
          </div>

          <div className="topbar-controls">
            <div className="dataset-badge">
              <span className="dataset-dot" />
              OFFLINE DATASET
            </div>

            <div className="timestamp-control">
              <span>
                Timestamp
              </span>

              <input
                value={timestamp}
                onChange={(event) =>
                  setTimestamp(
                    event.target
                      .value,
                  )
                }
              />

              <ChevronDown
                size={14}
              />
            </div>

            <button
              className="analyze-button"
              onClick={
                handleAnalyze
              }
              disabled={loading}
            >
              <Zap size={16} />

              {loading
                ? "Analyzing..."
                : "Analyze"}
            </button>

            <button
              className="icon-button"
              onClick={() =>
                setDarkMode(
                  (value) =>
                    !value,
                )
              }
              title="Toggle theme"
            >
              {darkMode
                ? "☀"
                : "☾"}
            </button>
          </div>
        </header>

        <main className="content">
          {error && (
            <div className="error-banner">
              <AlertTriangle
                size={17}
              />

              <div>
                <strong>
                  Operation failed
                </strong>

                <span>
                  {error}
                </span>
              </div>

              <button
                onClick={() =>
                  setError(null)
                }
              >
                ×
              </button>
            </div>
          )}

          {page ===
            "overview" && (
            <Overview
              timestamp={
                timestamp
              }
              analysis={
                analysis
              }
            />
          )}

          {page ===
            "incidents" && (
            <IncidentsPage />
          )}

          {page ===
            "forecast" && (
            <ForecastPage
              analysis={
                analysis
              }
            />
          )}

          {page ===
            "network" && (
            <PlaceholderPage
              icon={Network}
              title="Network Topology"
              description="Explore host communication relationships and attack surface."
            />
          )}

          {page ===
            "counterfactuals" && (
            <PlaceholderPage
              icon={GitBranch}
              title="Counterfactual Defense"
              description="Compare modeled defensive interventions before taking action."
            />
          )}

          {page ===
            "mitre" && (
            <PlaceholderPage
              icon={Target}
              title="MITRE ATT&CK"
              description="Review attack techniques and supporting evidence."
            />
          )}

          {page ===
            "system" && (
            <PlaceholderPage
              icon={Settings}
              title="System Status"
              description="Monitor ThreatMind components and backend connectivity."
            />
          )}
        </main>
      </div>
    </div>
  );
}

/* =========================================================
   OVERVIEW
========================================================= */

function Overview({
  timestamp,
  analysis,
}: {
  timestamp: string;
  analysis: SocAnalysis | null;
}) {
  const current =
    analysis?.current_state;

  const risk =
    analysis?.risk;

  const forecast =
    analysis?.forecast
      ?.trajectory ??
    analysis?.trajectory ??
    [];

  const decision =
    analysis?.decision;

  const recommendedAction: unknown =
    decision?.recommended_intervention ??
    decision?.intervention ??
    decision?.action ??
    "—";

  const target =
    typeof decision?.target ===
    "string"
      ? decision.target
      : "—";

  const riskLevel =
    risk?.risk_level ?? "—";

  const peakProbability =
    risk?.peak_probability ??
    risk?.peak_attack_probability;

  const attackCategory =
    getAttackCategory(
      analysis,
    );

  return (
    <>
      <section className="command-header">
        <div>
          <div className="section-kicker">
            <Activity size={14} />
            SECURITY OPERATIONS CENTER
          </div>

          <h2>
            Predictive network
            intelligence
          </h2>

          <p>
            ThreatMind models current
            network behavior, forecasts
            future attack risk, simulates
            defensive interventions,
            and supports SOC decisions.
          </p>
        </div>

        <div className="analysis-context">
          <span>
            ANALYSIS TIMESTAMP
          </span>

          <strong>
            {analysis?.timestamp ??
              timestamp}
          </strong>
        </div>
      </section>

      <section className="pipeline-banner">
        <PipelineStep
          icon={Activity}
          label="OBSERVE"
          description="Current network state"
        />

        <PipelineArrow />

        <PipelineStep
          icon={Radar}
          label="PREDICT"
          description="Future attack trajectory"
        />

        <PipelineArrow />

        <PipelineStep
          icon={GitBranch}
          label="SIMULATE"
          description="Counterfactual defenses"
        />

        <PipelineArrow />

        <PipelineStep
          icon={Shield}
          label="RECOMMEND"
          description="SOC decision"
        />
      </section>

      <section className="metric-grid">
        <MetricCard
          label="Risk Level"
          value={riskLevel}
          detail={
            analysis
              ? "Current assessment"
              : "Awaiting analysis"
          }
          icon={Shield}
          tone="warning"
        />

        <MetricCard
          label="Peak Probability"
          value={
            peakProbability !==
            undefined
              ? formatPercent(
                  peakProbability,
                )
              : "—"
          }
          detail={
            risk?.peak_horizon
              ? `Peak at H${risk.peak_horizon}`
              : "Awaiting forecast"
          }
          icon={Activity}
          tone="cyan"
        />

        <MetricCard
          label="Attack Category"
          value={
            attackCategory
          }
          detail={
            analysis
              ? "Predicted behavior"
              : "Awaiting analysis"
          }
          icon={Crosshair}
          tone="purple"
        />

        <MetricCard
          label="Recommended Action"
          value={formatAction(
            recommendedAction,
          )}
          detail={target}
          icon={Zap}
          tone="danger"
        />
      </section>

      <section className="dashboard-grid">
        <div className="panel forecast-card">
          <PanelHeader
            kicker="PREDICTION"
            title="Attack Forecast"
            action="H1 — H12"
          />

          <ForecastChart
            forecast={
              forecast
            }
          />
        </div>

        <div className="panel assessment-card">
          <PanelHeader
            kicker="RISK ANALYSIS"
            title="Current Assessment"
          />

          <div className="assessment-main">
            <div className="large-risk">
              {peakProbability !==
              undefined
                ? formatPercent(
                    peakProbability,
                  )
                : "—"}
            </div>

            <div className="risk-meta">
              <span className="stable-pill">
                {risk?.trend?.toUpperCase() ??
                  "WAITING"}
              </span>

              <span>
                Peak probability
              </span>
            </div>
          </div>

          <div className="risk-scale">
            <div className="risk-scale-labels">
              <span>
                0%
              </span>

              <span>
                Elevated threshold
              </span>

              <span>
                100%
              </span>
            </div>

            <div className="risk-track">
              <div
                className="risk-fill"
                style={{
                  width: `${Math.min(
                    100,
                    Math.max(
                      0,
                      (peakProbability ??
                        0) *
                        100,
                    ),
                  )}%`,
                }}
              />

              <div
                className="threshold-marker"
                style={{
                  left: `${Math.min(
                    100,
                    Math.max(
                      0,
                      (risk?.elevated_threshold ??
                        0.5) *
                        100,
                    ),
                  )}%`,
                }}
              />
            </div>
          </div>

          <div className="assessment-footer">
            <div>
              <span>
                Initial probability
              </span>

              <strong>
                {risk?.initial_attack_probability !==
                undefined
                  ? formatPercent(
                      risk.initial_attack_probability,
                    )
                  : "—"}
              </strong>
            </div>

            <div>
              <span>
                Peak horizon
              </span>

              <strong>
                {risk?.peak_horizon
                  ? `H${risk.peak_horizon}`
                  : "—"}
              </strong>
            </div>
          </div>
        </div>
      </section>

      <section className="dashboard-grid">
        <div className="panel">
          <PanelHeader
            kicker="OBSERVED NETWORK"
            title="Current Network State"
            action={
              analysis
                ? "REAL DATA"
                : "NO ANALYSIS"
            }
          />

          <div className="network-grid">
            <NetworkStat
              label="Flows"
              value={formatNumber(
                current?.flow_count,
              )}
            />

            <NetworkStat
              label="Packets"
              value={formatNumber(
                current?.packet_count,
              )}
            />

            <NetworkStat
              label="Bytes"
              value={formatNumber(
                current?.byte_count,
              )}
            />

            <NetworkStat
              label="Sources"
              value={formatNumber(
                current?.unique_sources,
              )}
            />

            <NetworkStat
              label="Destinations"
              value={formatNumber(
                current?.unique_destinations,
              )}
            />

            <NetworkStat
              label="Ports"
              value={formatNumber(
                current?.unique_ports,
              )}
            />

            <NetworkStat
              label="Packets / sec"
              value={formatDecimal(
                current?.packets_per_second,
              )}
            />

            <NetworkStat
              label="Bytes / sec"
              value={formatDecimal(
                current?.bytes_per_second,
              )}
            />
          </div>
        </div>

        <div className="panel recommendation-card">
          <PanelHeader
            kicker="COUNTERFACTUAL ENGINE"
            title="Recommended Intervention"
          />

          <div className="recommendation-main">
            <div className="recommendation-icon">
              <Shield size={22} />
            </div>

            <div>
              <span>
                DEFENSIVE ACTION
              </span>

              <strong>
                {formatAction(
                  recommendedAction,
                )}
              </strong>
            </div>
          </div>

          <div className="target-box">
            <span>
              TARGET
            </span>

            <code>
              {target}
            </code>
          </div>

          <div className="decision-note">
            <span>
              DECISION SUPPORT ONLY
            </span>

            <p>
              ThreatMind models the
              intervention outcome. The
              SOC analyst remains responsible
              for taking the actual action.
            </p>
          </div>
        </div>
      </section>
    </>
  );
}

/* =========================================================
   INCIDENTS
========================================================= */

function IncidentsPage() {
  const {
    data: incidents = [],
    error: incidentListError,
    isFetching: loading,
    refetch: refetchIncidents,
  } = useQuery({
    queryKey: ["incidents"],
    queryFn: ({ signal }) => listIncidents(signal),
  });

  const [
    selectedIncident,
    setSelectedIncident,
  ] =
    useState<Record<
      string,
      unknown
    > | null>(null);

  const [creating, setCreating] =
    useState(false);

  const [error, setError] =
    useState<string | null>(
      null,
    );
  const [loadErrorDismissed, setLoadErrorDismissed] =
    useState(false);

  const [timestamp, setTimestamp] =
    useState("1499431310.0");

  async function loadIncidents() {
    setLoadErrorDismissed(false);
    await refetchIncidents({ throwOnError: true });
  }

  async function handleCreateIncident() {
    const numericTimestamp =
      Number(timestamp);

    if (
      !Number.isFinite(
        numericTimestamp,
      )
    ) {
      setError(
        "Enter a valid timestamp.",
      );
      return;
    }

    setCreating(true);
    setError(null);

    try {
      const created =
        await createIncident(
          numericTimestamp,
        );

      await loadIncidents();

      await handleOpenIncident(
        created.incident_id,
      );
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to create incident.",
      );
    } finally {
      setCreating(false);
    }
  }

  async function handleOpenIncident(
    incidentId: string,
  ) {
    setError(null);

    try {
      const incident =
        await getIncident(
          incidentId,
        );

      setSelectedIncident(
        incident,
      );
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load incident.",
      );
    }
  }

  async function handleAdvanceStatus(
    incidentId: string,
    status: string,
  ) {
    setError(null);

    try {
      const updated =
        await updateIncidentStatus(
          incidentId,
          status,
        );

      setSelectedIncident(
        updated,
      );

      await loadIncidents();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to update incident.",
      );
    }
  }

  return (
    <section className="incidents-page">
      <div className="module-header">
        <div>
          <div className="section-kicker">
            <AlertTriangle size={14} />
            SECURITY INCIDENT MANAGEMENT
          </div>

          <h2>
            Incident Lifecycle
          </h2>

          <p>
            Persistent SOC incidents
            generated from real
            ThreatMind analysis.
          </p>
        </div>

        <div className="incident-create">
          <input
            value={timestamp}
            onChange={(event) =>
              setTimestamp(
                event.target
                  .value,
              )
            }
            placeholder="Timestamp"
          />

          <button
            className="analyze-button"
            onClick={
              handleCreateIncident
            }
            disabled={creating}
          >
            <Zap size={15} />

            {creating
              ? "Creating..."
              : "Create Incident"}
          </button>
        </div>
      </div>

      {(error ||
        (!loadErrorDismissed &&
          incidentListError)) && (
        <div className="error-banner">
          <AlertTriangle
            size={17}
          />

          <div>
            <strong>
              Incident operation failed
            </strong>

            <span>
              {error ??
                incidentListError?.message ??
                "Unable to load incidents."}
            </span>
          </div>

          <button
            onClick={() => {
              setError(null);
              setLoadErrorDismissed(true);
            }}
          >
            ×
          </button>
        </div>
      )}

      <div className="lifecycle-banner">
        {LIFECYCLE_STAGES.map(
          (stage, index) => (
            <div
              key={stage}
              className="lifecycle-group"
            >
              <LifecycleStage
                label={stage}
                active={
                  index === 0
                }
              />

              {index <
                LIFECYCLE_STAGES.length -
                  1 && (
                <span className="lifecycle-arrow">
                  →
                </span>
              )}
            </div>
          ),
        )}
      </div>

      <div className="incidents-layout">
        <div className="panel incidents-list-panel">
          <PanelHeader
            kicker="PERSISTENT INCIDENTS"
            title="Incident Queue"
            action={`${incidents.length} INCIDENTS`}
          />

          {loading ? (
            <div className="empty-state">
              <Activity size={22} />
              Loading incidents...
            </div>
          ) : incidents.length ===
            0 ? (
            <div className="empty-state">
              <Shield size={22} />

              <strong>
                No incidents yet
              </strong>

              <span>
                Create an incident from
                a valid analyzed
                timestamp.
              </span>
            </div>
          ) : (
            <div className="incident-list">
              {incidents.map(
                (incident) => (
                  <button
                    key={
                      incident.incident_id
                    }
                    className={`incident-row ${
                      selectedIncident?.incident_id ===
                      incident.incident_id
                        ? "selected"
                        : ""
                    }`}
                    onClick={() =>
                      void handleOpenIncident(
                        incident.incident_id,
                      )
                    }
                  >
                    <div className="incident-row-main">
                      <div className="incident-id">
                        {
                          incident.incident_id
                        }
                      </div>

                      <div className="incident-meta">
                        {
                          incident.attack_category ??
                          "UNKNOWN"
                        }
                      </div>
                    </div>

                    <div className="incident-row-center">
                      <span
                        className={`status-pill ${getStatusClass(
                          incident.status,
                        )}`}
                      >
                        {
                          incident.status ??
                          "UNKNOWN"
                        }
                      </span>
                    </div>

                    <div className="incident-row-risk">
                      <strong>
                        {incident.peak_attack_probability !==
                        undefined
                          ? formatPercent(
                              incident.peak_attack_probability,
                            )
                          : "—"}
                      </strong>

                      <span>
                        H
                        {incident.peak_horizon ??
                          "—"}
                      </span>
                    </div>
                  </button>
                ),
              )}
            </div>
          )}
        </div>

        <IncidentDetails
          incident={
            selectedIncident
          }
          onAdvanceStatus={
            handleAdvanceStatus
          }
        />
      </div>
    </section>
  );
}

function LifecycleStage({
  label,
  active = false,
}: {
  label: string;
  active?: boolean;
}) {
  return (
    <div
      className={`lifecycle-stage ${
        active
          ? "active"
          : ""
      }`}
    >
      <span className="lifecycle-dot" />
      <strong>
        {label}
      </strong>
    </div>
  );
}

function IncidentDetails({
  incident,
  onAdvanceStatus,
}: {
  incident:
    | Record<
        string,
        unknown
      >
    | null;

  onAdvanceStatus: (
    incidentId: string,
    status: string,
  ) => Promise<void>;
}) {
  if (!incident) {
    return (
      <div className="panel incident-details empty-details">
        <Crosshair size={28} />

        <h3>
          Select an incident
        </h3>

        <p>
          Select an incident from
          the queue to inspect its
          evidence, prediction,
          simulation and lifecycle.
        </p>
      </div>
    );
  }

  const incidentId =
    typeof incident.incident_id ===
    "string"
      ? incident.incident_id
      : "UNKNOWN";

  const status =
    typeof incident.status ===
    "string"
      ? incident.status
      : "UNKNOWN";

  const riskLevel =
    typeof incident.risk_level ===
    "string"
      ? incident.risk_level
      : "—";

  const probability =
    typeof incident.peak_attack_probability ===
    "number"
      ? incident.peak_attack_probability
      : undefined;

  const category =
    typeof incident.attack_category ===
    "string"
      ? incident.attack_category
      : "—";

  const horizon =
    typeof incident.peak_horizon ===
    "number"
      ? incident.peak_horizon
      : undefined;

  const recommended =
    incident.recommended_intervention;

  const uncertainties =
    Array.isArray(
      incident.uncertainties,
    )
      ? incident.uncertainties
      : [];

  const nextStatus =
    getNextStatus(status);

  return (
    <div className="panel incident-details">
      <PanelHeader
        kicker="INCIDENT DETAIL"
        title={incidentId}
        action={status}
      />

      <div className="detail-risk">
        <div>
          <span>
            RISK LEVEL
          </span>

          <strong>
            {riskLevel}
          </strong>
        </div>

        <div>
          <span>
            PEAK PROBABILITY
          </span>

          <strong>
            {probability !==
            undefined
              ? formatPercent(
                  probability,
                )
              : "—"}
          </strong>
        </div>

        <div>
          <span>
            PEAK HORIZON
          </span>

          <strong>
            {horizon !==
            undefined
              ? `H${horizon}`
              : "—"}
          </strong>
        </div>
      </div>

      <div className="detail-section">
        <span className="detail-label">
          ATTACK CATEGORY
        </span>

        <div className="detail-value">
          {category}
        </div>
      </div>

      <div className="detail-section">
        <span className="detail-label">
          RECOMMENDED INTERVENTION
        </span>

        <div className="intervention-box">
          <Shield size={18} />

          <code>
            {formatAction(
              recommended,
            )}
          </code>
        </div>
      </div>

      <div className="detail-section">
        <span className="detail-label">
          LIFECYCLE
        </span>

        <div className="detail-lifecycle">
          {LIFECYCLE_STAGES.map(
            (stage) => (
              <div
                key={stage}
                className={`detail-stage ${
                  stage ===
                  status
                    ? "current"
                    : ""
                } ${
                  isStageCompleted(
                    stage,
                    status,
                  )
                    ? "completed"
                    : ""
                }`}
              >
                <span />
                {stage}
              </div>
            ),
          )}
        </div>
      </div>

      {uncertainties.length >
        0 && (
        <div className="detail-section">
          <span className="detail-label">
            MODEL UNCERTAINTIES
          </span>

          <div className="uncertainty-list">
            {uncertainties.map(
              (
                item,
                index,
              ) => (
                <div
                  key={
                    index
                  }
                >
                  <span>
                    •
                  </span>

                  {String(
                    item,
                  )}
                </div>
              ),
            )}
          </div>
        </div>
      )}

      {nextStatus && (
        <button
          className="advance-button"
          onClick={() =>
            void onAdvanceStatus(
              incidentId,
              nextStatus,
            )
          }
        >
          <ChevronDown
            size={16}
          />

          Advance to{" "}
          {nextStatus}
        </button>
      )}
    </div>
  );
}

/* =========================================================
   FORECAST
========================================================= */

function ForecastPage({
  analysis,
}: {
  analysis:
    | SocAnalysis
    | null;
}) {
  const forecast =
    analysis?.forecast
      ?.trajectory ??
    analysis?.trajectory ??
    [];

  return (
    <section className="module-page">
      <div className="module-header">
        <div>
          <div className="section-kicker">
            <Radar size={14} />
            TEMPORAL PREDICTION ENGINE
          </div>

          <h2>
            Attack Forecast
          </h2>

          <p>
            H1–H12 predicted attack
            trajectory generated by
            ThreatMind.
          </p>
        </div>
      </div>

      <div className="panel">
        <PanelHeader
          kicker="FORECAST TRAJECTORY"
          title="Future Attack Probability"
          action="H1 — H12"
        />

        <ForecastChart
          forecast={forecast}
        />
      </div>

      {forecast.length >
        0 && (
        <div className="forecast-table panel">
          <PanelHeader
            kicker="FORECAST DATA"
            title="Prediction Horizon"
          />

          <div className="table-header">
            <span>
              HORIZON
            </span>

            <span>
              PROBABILITY
            </span>

            <span>
              CATEGORY
            </span>
          </div>

          {forecast.map(
            (
              point,
              index,
            ) => {
              const probability =
                point.attack_probability ??
                point.probability ??
                0;

              return (
                <div
                  className="table-row"
                  key={
                    index
                  }
                >
                  <strong>
                    H
                    {point.horizon ??
                      point.step ??
                      index +
                        1}
                  </strong>

                  <span>
                    {formatPercent(
                      probability,
                    )}
                  </span>

                  <span>
                    {typeof point.category === "string"
    ? point.category
    : "—"}
                  </span>
                </div>
              );
            },
          )}
        </div>
      )}
    </section>
  );
}

/* =========================================================
   FORECAST CHART
========================================================= */

function ForecastChart({
  forecast,
}: {
  forecast: ForecastPoint[];
}) {
  if (!forecast.length) {
    return (
      <div className="forecast-empty">
        <Radar size={24} />

        <span>
          Run an analysis to
          generate the H1–H12
          attack forecast.
        </span>
      </div>
    );
  }

  const values =
    forecast.map(
      (point) =>
        point.attack_probability ??
        point.probability ??
        0,
    );

  const max = Math.max(
    0.5,
    ...values,
  );

  const min = Math.min(
    0,
    ...values,
  );

  const range =
    max - min || 1;

  const width = 900;
  const height = 300;

  const points =
    values
      .map(
        (
          value,
          index,
        ) => {
          const x =
            forecast.length ===
            1
              ? width / 2
              : (index /
                  (forecast.length -
                    1)) *
                width;

          const y =
            height -
            ((value - min) /
              range) *
              height;

          return `${x},${y}`;
        },
      )
      .join(" ");

  const areaPoints =
    `0,${height} ${points} ${width},${height}`;

  return (
    <div className="forecast-chart">
      <div className="threshold-line">
        <span>
          50% threshold
        </span>
      </div>

      <div className="chart-area">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          className="forecast-svg"
        >
          <polygon
            points={
              areaPoints
            }
            fill="rgba(34,211,238,0.08)"
          />

          <polyline
            points={points}
            fill="none"
            stroke="#22d3ee"
            strokeWidth="3"
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {values.map(
            (
              value,
              index,
            ) => {
              const x =
                forecast.length ===
                1
                  ? width / 2
                  : (index /
                      (forecast.length -
                        1)) *
                    width;

              const y =
                height -
                ((value - min) /
                  range) *
                  height;

              return (
                <circle
                  key={
                    index
                  }
                  cx={x}
                  cy={y}
                  r="4"
                  fill="#22d3ee"
                />
              );
            },
          )}
        </svg>
      </div>

      <div className="chart-axis">
        {forecast.map(
          (
            point,
            index,
          ) => (
            <span
              key={
                index
              }
            >
              H
              {point.horizon ??
                point.step ??
                index +
                  1}
            </span>
          ),
        )}
      </div>
    </div>
  );
}

/* =========================================================
   HELPERS
========================================================= */

function getAttackCategory(
  analysis: SocAnalysis | null,
): string {
  const trajectory =
    analysis?.forecast
      ?.trajectory ??
    analysis?.trajectory ??
    [];

  const category =
    trajectory.find(
      (point) =>
        typeof point.category ===
        "string",
    )?.category;

  return typeof category ===
    "string"
    ? category
    : "—";
}

function formatPercent(
  value: number,
): string {
  const normalized =
    value <= 1
      ? value * 100
      : value;

  return `${normalized.toFixed(
    2,
  )}%`;
}

function formatNumber(
  value?: number,
): string {
  if (
    value === undefined ||
    value === null
  ) {
    return "—";
  }

  return new Intl.NumberFormat(
    "en-US",
  ).format(value);
}

function formatDecimal(
  value?: number,
): string {
  if (
    value === undefined ||
    value === null
  ) {
    return "—";
  }

  return value.toFixed(2);
}

function formatAction(
  value: unknown,
): string {
  if (
    value === undefined ||
    value === null
  ) {
    return "—";
  }

  if (
    typeof value ===
    "string"
  ) {
    if (
      !value.trim() ||
      value === "—"
    ) {
      return "—";
    }

    return value
      .replace(
        /_/g,
        " ",
      )
      .toUpperCase();
  }

  if (
    typeof value ===
    "object"
  ) {
    const objectValue =
      value as Record<
        string,
        unknown
      >;

    const action =
      objectValue.action ??
      objectValue.intervention ??
      objectValue.intervention_type ??
      objectValue.type ??
      objectValue.name;

    if (
      typeof action ===
      "string"
    ) {
      return action
        .replace(
          /_/g,
          " ",
        )
        .toUpperCase();
    }

    return "—";
  }

  return String(value);
}

function getNextStatus(
  status: string,
): string | null {
  const normalized =
    status.toUpperCase();

  const index =
    LIFECYCLE_STAGES.indexOf(
      normalized as
        (typeof LIFECYCLE_STAGES)[number],
    );

  if (
    index === -1 ||
    index >=
      LIFECYCLE_STAGES.length -
        1
  ) {
    return null;
  }

  return LIFECYCLE_STAGES[
    index + 1
  ];
}

function isStageCompleted(
  stage: string,
  current: string,
): boolean {
  const stageIndex =
    LIFECYCLE_STAGES.indexOf(
      stage as
        (typeof LIFECYCLE_STAGES)[number],
    );

  const currentIndex =
    LIFECYCLE_STAGES.indexOf(
      current.toUpperCase() as
        (typeof LIFECYCLE_STAGES)[number],
    );

  return (
    stageIndex !== -1 &&
    currentIndex !== -1 &&
    stageIndex < currentIndex
  );
}

function getStatusClass(
  status?: string,
): string {
  switch (
    status?.toUpperCase()
  ) {
    case "DETECTED":
      return "detected";

    case "ASSESSED":
      return "assessed";

    case "FORECASTED":
      return "forecasted";

    case "SIMULATED":
      return "simulated";

    case "RECOMMENDED":
      return "recommended";

    default:
      return "";
  }
}

/* =========================================================
   UI COMPONENTS
========================================================= */

function MetricCard({
  label,
  value,
  detail,
  icon: Icon,
  tone,
}: {
  label: string;
  value: string;
  detail: string;
  icon: typeof Shield;
  tone:
    | "warning"
    | "cyan"
    | "purple"
    | "danger";
}) {
  return (
    <div
      className={`metric-card ${tone}`}
    >
      <div className="metric-top">
        <span>
          {label}
        </span>

        <div className="metric-icon">
          <Icon size={17} />
        </div>
      </div>

      <strong>
        {value}
      </strong>

      <small>
        {detail}
      </small>
    </div>
  );
}

function PanelHeader({
  kicker,
  title,
  action,
}: {
  kicker: string;
  title: string;
  action?: string;
}) {
  return (
    <div className="panel-header">
      <div>
        <span className="panel-kicker">
          {kicker}
        </span>

        <h3>
          {title}
        </h3>
      </div>

      {action && (
        <span className="panel-action">
          {action}
        </span>
      )}
    </div>
  );
}

function PipelineStep({
  icon: Icon,
  label,
  description,
}: {
  icon: typeof Activity;
  label: string;
  description: string;
}) {
  return (
    <div className="pipeline-step">
      <div className="pipeline-icon">
        <Icon size={17} />
      </div>

      <div>
        <strong>
          {label}
        </strong>

        <span>
          {description}
        </span>
      </div>
    </div>
  );
}

function PipelineArrow() {
  return (
    <div className="pipeline-arrow">
      →
    </div>
  );
}

function NetworkStat({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="network-stat">
      <span>
        {label}
      </span>

      <strong>
        {value}
      </strong>
    </div>
  );
}

function PlaceholderPage({
  icon: Icon,
  title,
  description,
}: {
  icon: typeof Activity;
  title: string;
  description: string;
}) {
  return (
    <section className="placeholder-page">
      <div className="placeholder-icon">
        <Icon size={28} />
      </div>

      <div>
        <span className="section-kicker">
          THREATMIND MODULE
        </span>

        <h2>
          {title}
        </h2>

        <p>
          {description}
        </p>
      </div>

      <div className="coming-soon">
        <Terminal size={15} />
        Module integration in progress
      </div>
    </section>
  );
}

export default App;