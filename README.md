# ThreatMind

## Predictive Cyber Attack World Model with Counterfactual Defense Planning

ThreatMind is a predictive cybersecurity decision-support platform designed to understand how a network evolves over time, predict possible future attack trajectories, simulate defensive interventions, and identify effective defense strategies.

Instead of only detecting attacks after suspicious activity occurs, ThreatMind focuses on the question:

> **"What is likely to happen next, and what defensive action would reduce the future risk?"**

The system models network behavior as a dynamic probabilistic world and uses temporal machine learning, graph-based network modeling, multi-step forecasting, MITRE ATT&CK mapping, explainability, and counterfactual simulation to support proactive cyber defense.

---

## Table of Contents

* [Overview](#overview)
* [Problem](#problem)
* [Solution](#solution)
* [Core Capabilities](#core-capabilities)
* [System Architecture](#system-architecture)
* [ThreatMind Pipeline](#threatmind-pipeline)
* [Key Components](#key-components)

  * [Telemetry Ingestion](#1-telemetry-ingestion)
  * [Feature Engineering](#2-feature-engineering)
  * [Temporal Network States](#3-temporal-network-states)
  * [Dynamic Network Graph](#4-dynamic-network-graph)
  * [Temporal Graph Model](#5-temporal-graph-model)
  * [Probabilistic World Model](#6-probabilistic-world-model)
  * [Multi-Step Attack Trajectories](#7-multi-step-attack-trajectories)
  * [MITRE ATT&CK Mapping](#8-mitre-attck-mapping)
  * [Explainability](#9-explainability)
  * [Counterfactual Defense Simulation](#10-counterfactual-defense-simulation)
  * [Defense Optimization](#11-defense-optimization)
  * [Real-Time Streaming](#12-real-time-streaming)
  * [SOC Dashboard](#13-soc-dashboard)
* [Technology Stack](#technology-stack)
* [Project Structure](#project-structure)
* [Data](#data)
* [Database Architecture](#database-architecture)
* [API](#api)
* [Installation](#installation)
* [Development](#development)
* [Model Development](#model-development)
* [Evaluation](#evaluation)
* [Security](#security)
* [Testing](#testing)
* [Deployment](#deployment)
* [Development Roadmap](#development-roadmap)
* [Research Direction](#research-direction)
* [Future Extensions](#future-extensions)
* [Team](#team)
* [Project Status](#project-status)
* [License](#license)

---

# Overview

Traditional intrusion detection systems primarily focus on identifying malicious activity from current or historical observations.

ThreatMind extends this idea toward **predictive and decision-oriented cybersecurity**.

The system receives network telemetry such as PCAP or NetFlow-derived information and converts it into temporal representations of network behavior.

These representations are used to:

1. Understand the current network state.
2. Predict possible future states.
3. Generate multiple possible attack trajectories.
4. Map predicted behaviors to MITRE ATT&CK techniques.
5. Explain why a trajectory is considered risky.
6. Simulate defensive interventions.
7. Estimate the effect of those interventions.
8. Compare defense strategies using risk reduction and operational cost.

---

# Problem

Modern networks are dynamic.

Hosts appear and disappear, communication patterns change, services become exposed, and attackers can move through multiple stages of an intrusion.

A conventional detection pipeline can identify suspicious activity, but detection alone does not answer several important questions:

* What could happen next?
* Which hosts could become compromised?
* How could an attacker move through the network?
* Which attack trajectory is most likely?
* What happens if a host is isolated?
* What happens if a port is blocked?
* Which defensive action provides the highest risk reduction?
* What operational cost or service disruption would each defense introduce?

ThreatMind is designed around these predictive and counterfactual questions.

---

# Solution

ThreatMind models the network as a changing state over time:

```text
S(t) → S(t+1) → S(t+2) → S(t+3) ...
```

The system learns a transition model:

```text
P(S(t+1) | S(t))
```

and uses it to generate possible future trajectories.

A simplified representation is:

```text
Current Network State
        ↓
Learned World Model
        ↓
Future State Distribution
        ↓
Multiple Possible Trajectories
        ↓
Attack Behaviour
        ↓
Defensive Intervention
        ↓
Counterfactual Future
        ↓
Defense Comparison
```

The goal is not simply to label the current traffic as malicious or benign.

The goal is to reason about **possible future network evolution** and evaluate defensive actions before applying them to a real network.

---

# Core Capabilities

ThreatMind is organized around four major capabilities:

## 1. Understand

Analyze network telemetry and construct a representation of the current network state.

## 2. Predict

Forecast possible future network states and attack trajectories.

## 3. Simulate

Apply hypothetical defensive interventions to simulated copies of the network state.

## 4. Recommend

Compare possible interventions and identify actions that provide strong risk reduction while considering operational cost and service disruption.

---

# System Architecture

```text
                 NETWORK TELEMETRY
                  PCAP / NetFlow
                        │
                        ▼
              ┌───────────────────┐
              │ Telemetry Ingestion│
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Feature Extraction│
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Temporal Windowing│
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Network State S(t)│
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Dynamic Network   │
              │ Graph             │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Temporal Graph    │
              │ Model             │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Probabilistic     │
              │ World Model       │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ K-Step Trajectory │
              │ Rollouts          │
              └─────────┬─────────┘
                        │
              ┌─────────┴──────────┐
              ▼                    ▼
      MITRE ATT&CK            Explainability
              │                    │
              └─────────┬──────────┘
                        ▼
              ┌───────────────────┐
              │ Counterfactual    │
              │ Engine            │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Intervention      │
              │ Simulator         │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Defense Optimizer  │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ ThreatMind SOC     │
              │ Dashboard          │
              └───────────────────┘
```

---

# ThreatMind Pipeline

The complete processing pipeline is:

```text
PCAP / NetFlow
      ↓
Ingestion
      ↓
Flow Aggregation
      ↓
Feature Extraction
      ↓
Data Cleaning
      ↓
Temporal Windowing
      ↓
Network State Construction
      ↓
Dynamic Graph Construction
      ↓
Temporal Graph Representation
      ↓
World Model
      ↓
Future State Prediction
      ↓
K-Step Rollout
      ↓
Attack Trajectory Generation
      ↓
MITRE ATT&CK Mapping
      ↓
Risk Explanation
      ↓
Counterfactual Simulation
      ↓
Defense Optimization
      ↓
SOC Dashboard
```

---

# Key Components

## 1. Telemetry Ingestion

ThreatMind is designed to work with network telemetry including:

* PCAP
* NetFlow-like flow records
* Network session information
* Simulated real-time telemetry

Initial development focuses on PCAP-based datasets.

The ingestion layer extracts information such as:

* Source IP
* Destination IP
* Source port
* Destination port
* Protocol
* Duration
* Packet count
* Byte count
* Packet rates
* Byte rates
* TCP flags

---

## 2. Feature Engineering

Raw network records are transformed into machine-learning-ready features.

The preprocessing pipeline includes:

* Duplicate removal
* Invalid record handling
* Missing-value handling
* Irrelevant-field removal
* Categorical encoding
* Numerical normalization
* Flow aggregation
* Statistical feature generation

Example derived features include:

```text
packets_per_second
bytes_per_second
connection_frequency
average_packet_size
unique_destination_ports
unique_destination_hosts
TCP_flag_patterns
```

The LSTM world models use a fixed, ordered 26-feature network-state contract
defined in `models/world_model/feature_schema.py`. The order is part of the
checkpoint format; callers must not reorder features or substitute similarly
named CIC-IDS2017 baseline features.

| # | Feature | Meaning and unit |
|---:|---|---|
| 1 | `flow_count` | Bidirectional endpoint flows observed in the window (flows). |
| 2 | `packet_count` | IPv4 packets observed in the window (packets). |
| 3 | `byte_count` | Captured frame lengths summed from packets (bytes). |
| 4 | `unique_sources` | Distinct first-seen source endpoints for bidirectional flows (addresses). |
| 5 | `unique_destinations` | Distinct first-seen destination endpoints for bidirectional flows (addresses). |
| 6 | `unique_ports` | Distinct non-null source and destination ports (ports). |
| 7–11 | `syn_count`, `ack_count`, `rst_count`, `fin_count`, `psh_count` | Distinct TCP flag masks per flow containing each flag (flow flag masks). |
| 12 | `mean_flow_duration` | Mean first-to-last packet duration within each window (seconds). |
| 13 | `mean_packets_per_flow` | Mean packets per bidirectional flow (packets/flow). |
| 14 | `mean_bytes_per_flow` | Mean captured bytes per bidirectional flow (bytes/flow). |
| 15 | `packets_per_second` | Packet count divided by the fixed five-second window (packets/second). |
| 16 | `bytes_per_second` | Captured byte count divided by the fixed five-second window (bytes/second). |
| 17–18 | `mean_ttl`, `std_ttl` | Mean and population standard deviation of IPv4 TTL (hops). |
| 19–20 | `mean_tcp_window`, `std_tcp_window` | Mean and population standard deviation of TCP window size (bytes). |
| 21–22 | `mean_payload_size`, `std_payload_size` | Mean and population standard deviation of observed payload bytes. |
| 23 | `fragment_count` | IPv4 packets with fragmentation flags or a non-zero fragment offset (packets). |
| 24–26 | `mean_iat`, `std_iat`, `max_iat` | Mean, population standard deviation, and maximum observed packet inter-arrival time (seconds). |

Non-TCP packets explicitly contribute zero TCP-window bytes; payload bytes are
measured only for TCP and UDP, with other protocols contributing zero. The first
processed packet in a capture has an inter-arrival time of zero. Missing,
null, non-finite, or out-of-domain required values are rejected rather than
silently replaced. Model histories require 60 ordered states at exact
five-second intervals; ingestion does not synthesize idle windows to bridge
unobserved gaps.

Offline PCAP extraction and live ingestion share normalized packet validation
and flow-to-state aggregation. `preprocessing/temporal/build_states_from_pcap.py`
uses the packet-feature-complete DPKT path; the legacy
`preprocessing/temporal/temporal_flow_builder.py` does not provide the required
packet-level statistics and is not suitable for producing model-ready states.
The CIC-IDS2017 flow-derived baseline pipeline has separate feature definitions
and is not interchangeable with this 26-feature schema.

Model inputs are scaled only at the model boundary. Forecast outputs are
inverse-transformed into raw feature space, projected onto documented
non-negative and physical bounds, and then scaled again if used as recursive
model input. Any projection is included in trajectory uncertainty metadata.
This keeps representation boundaries explicit; it does not establish
scientific validity of a forecast or counterfactual.

Graph snapshots use a separate 17-node, 11-edge, and 10-graph-feature
representation. Edges remain directed from source to destination. Existing
multi-valued edge attributes are averaged in sorted order; an empty port list
represents a non-applicable port as zero, while missing or null graph features
are rejected. Graph training targets must be the next contiguous five-second
snapshot. A read-only check found three stored sequence targets that cross a
timestamp gap (two train, one test); `GraphDataset.target` rejects them. The
ignored graph archive has not been regenerated as part of this change, so
rebuild it from validated snapshots before graph training or evaluation.

---

## 3. Temporal Network States

Network activity is divided into time windows.

For example:

```text
0s ───────── 5s
     S(t)

5s ───────── 10s
     S(t+1)

10s ──────── 15s
     S(t+2)
```

Each window represents a network state.

The model learns relationships such as:

```text
S(t) → S(t+1)
```

and eventually:

```text
S(t) → S(t+1) → S(t+2) → ... → S(t+k)
```

The initial temporal window can be configured during experimentation rather than being permanently fixed.

---

## 4. Dynamic Network Graph

The network is represented as a graph.

### Nodes

Network hosts are represented as nodes.

```text
Host A
Host B
Host C
Host D
```

### Edges

Communication between hosts becomes an edge.

```text
Host A ───────→ Host B
```

Edges can contain attributes such as:

* Protocol
* Port
* Packets
* Bytes
* Duration
* Frequency
* TCP flags

A simplified graph can therefore represent:

```text
          ┌──────────┐
          │ Host A   │
          └────┬─────┘
               │
          TCP/443
               │
               ▼
          ┌──────────┐
          │ Host B   │
          └────┬─────┘
               │
          TCP/22
               │
               ▼
          ┌──────────┐
          │ Host C   │
          └──────────┘
```

NetworkX will initially be used for graph processing and experimentation, with Neo4j considered for more advanced graph storage and visualization.

---

## 5. Temporal Graph Model

A static graph only represents one network snapshot.

ThreatMind needs to understand how the graph changes over time.

The temporal graph model is therefore responsible for learning patterns such as:

```text
G(t) → G(t+1)
```

Possible model architectures include:

* GraphSAGE
* Graph Attention Networks
* Temporal GNN architectures

The implementation will select and evaluate an appropriate architecture rather than unnecessarily combining multiple models.

The primary goal is to learn useful temporal representations of network behavior.

---

## 6. Probabilistic World Model

The central concept of ThreatMind is the **network world model**.

Instead of producing only a single deterministic prediction, the system models possible future states.

Conceptually:

```text
P(S(t+1) | S(t))
```

The model can represent uncertainty about the future.

For example:

```text
Current State
     │
     ├── Future A ── 0.55
     │
     ├── Future B ── 0.30
     │
     └── Future C ── 0.15
```

These probabilities will be generated by the trained model rather than manually assigned.

---

## 7. Multi-Step Attack Trajectories

ThreatMind recursively rolls the world model forward.

Instead of predicting only:

```text
S(t+1)
```

it can generate:

```text
S(t+1)
S(t+2)
S(t+3)
...
S(t+k)
```

Multiple branches can be maintained:

```text
                    Current State
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
             S1         S2         S3
             │          │          │
          ┌──┴──┐    ┌──┴──┐    ┌──┴──┐
          ▼     ▼    ▼     ▼    ▼     ▼
         S11   S12  S21   S22  S31   S32
```

This allows ThreatMind to reason about multiple possible future trajectories rather than relying on one predicted path.

---

## 8. MITRE ATT&CK Mapping

Predicted attack-related behaviors can be mapped to the MITRE ATT&CK framework.

Conceptually:

```text
Model State
     ↓
Observed / Predicted Behaviour
     ↓
MITRE ATT&CK Technique
```

Each mapping can contain:

* Technique ID
* Technique name
* Confidence
* Supporting evidence

The mapping is intended to make predictions easier for security analysts to interpret.

---

## 9. Explainability

ThreatMind should not simply display:

```text
Risk = HIGH
```

It should provide evidence explaining why a prediction is considered risky.

Potential evidence includes:

* Unusual internal communication
* New host-to-host communication
* Unexpected port activity
* Abnormal packet rates
* Changes in communication frequency
* Suspicious network behavior

The explainability layer will expose the features and network relationships contributing to a prediction.

---

## 10. Counterfactual Defense Simulation

This is one of the key differentiating components of ThreatMind.

The system asks:

> **What would happen if we applied a particular defensive action?**

Possible interventions include:

```text
Block IP
Block Port
Isolate Host
Disable Connection
Segment Network
```

The intervention is applied to a **simulated copy** of the network state.

```text
                Current Network
                       │
              ┌────────┴────────┐
              │                 │
              ▼                 ▼
        Normal Future     Intervention
                              │
                              ▼
                     Counterfactual Future
```

The simulation does **not** automatically modify the real network.

---

## 11. Defense Optimization

Different interventions can have different costs.

For example:

```text
Isolate Host
    ↓
High Risk Reduction
    +
High Service Disruption
```

while:

```text
Block Port
    ↓
Moderate Risk Reduction
    +
Lower Operational Cost
```

ThreatMind uses a conceptual defense score:

```text
Defense Score =
Risk Reduction
− Operational Cost
− Service Disruption
```

The optimizer can compare simulated interventions and rank candidate defensive strategies.

---

## 12. Real-Time Streaming

The long-term architecture supports streaming telemetry.

Conceptually:

```text
Network
   ↓
Telemetry Stream
   ↓
Stream Processing
   ↓
Feature Extraction
   ↓
ThreatMind Inference
   ↓
World Model
   ↓
Prediction
   ↓
Defense Simulation
   ↓
SOC Dashboard
```

For development and demonstration, a simulated telemetry stream can be used before integrating with live infrastructure.

---

## 13. SOC Dashboard

The frontend will provide a security-operations view of the ThreatMind system.

The dashboard is intended to display:

### Network State

```text
Hosts
Connections
Protocols
Traffic
Network Graph
```

### Threat Prediction

```text
Current Risk
Predicted Risk
Future States
Attack Trajectories
```

### Explainability

```text
Why is this trajectory risky?
Which features contributed?
Which hosts are involved?
```

### MITRE ATT&CK

```text
Technique
Technique ID
Confidence
Evidence
```

### Counterfactual Simulation

```text
Intervention
Risk Before
Risk After
Risk Reduction
Operational Cost
Service Disruption
```

### Defense Recommendation

```text
Recommended Action
Expected Risk Reduction
Cost
Disruption
Confidence
```

---

# Technology Stack

## Backend

| Technology | Purpose          |
| ---------- | ---------------- |
| Python     | Core development |
| FastAPI    | REST API         |
| Uvicorn    | API server       |
| SQLAlchemy | Database ORM     |
| Pydantic   | Data validation  |

## Data Processing

| Technology   | Purpose                        |
| ------------ | ------------------------------ |
| Pandas       | Tabular processing             |
| NumPy        | Numerical computation          |
| PyArrow      | Efficient data handling        |
| Scikit-learn | Classical ML and preprocessing |

## Machine Learning

| Technology        | Purpose                  |
| ----------------- | ------------------------ |
| PyTorch           | Deep learning            |
| PyTorch Geometric | Graph neural networks    |
| Scikit-learn      | Baselines and evaluation |

## Network / Graph Processing

| Technology | Purpose                         |
| ---------- | ------------------------------- |
| Scapy      | PCAP processing                 |
| NetworkX   | Graph construction and analysis |
| Neo4j      | Advanced graph storage          |

## Database

| Technology | Purpose                            |
| ---------- | ---------------------------------- |
| PostgreSQL | Persistent application data        |
| Redis      | Caching / streaming infrastructure |

## Frontend

| Technology | Purpose              |
| ---------- | -------------------- |
| React      | SOC dashboard        |
| TypeScript | Frontend development |

## Infrastructure

| Technology     | Purpose                        |
| -------------- | ------------------------------ |
| Docker         | Containerization               |
| Docker Compose | Local multi-service deployment |

---

# Project Structure

```text
ThreatMind/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── database.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── network.py
│   │
│   ├── schemas/
│   ├── api/
│   ├── services/
│   └── core/
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── tsconfig.json
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── external/
│   └── README.md
│
├── models/
│   ├── checkpoints/
│   ├── trained/
│   └── README.md
│
├── preprocessing/
│   ├── ingestion/
│   ├── cleaning/
│   ├── features/
│   └── temporal/
│
├── graph/
│   ├── construction/
│   ├── features/
│   └── temporal/
│
├── forecasting/
│   ├── baselines/
│   ├── temporal/
│   ├── world_model/
│   └── rollout/
│
├── counterfactual/
│   ├── interventions/
│   ├── simulator/
│   └── optimizer/
│
├── explainability/
│   ├── attribution/
│   └── evidence/
│
├── mitre/
│   ├── mapping/
│   └── knowledge/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── models/
│
├── notebooks/
│
├── docker-compose.yml
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

# Data

## Initial Dataset

The initial development dataset is planned around:

**CIC-IDS2017**

The dataset provides labeled network traffic suitable for developing and evaluating intrusion-detection and predictive modeling components.

Potential future datasets include:

* CSE-CIC-IDS2018
* UNSW-NB15
* CIC-DDoS2019
* TON_IoT

Dataset selection may evolve as the modeling requirements become clearer.

---

# Database Architecture

ThreatMind uses PostgreSQL for persistent application data.

The planned core entities include:

```text
network_sessions
network_events
network_states
predictions
attack_trajectories
mitre_techniques
interventions
simulation_results
```

Conceptual relationship:

```text
Network Sessions
       ↓
Network Events
       ↓
Network States
       ↓
Predictions
       ↓
Attack Trajectories
       ↓
MITRE Techniques
       ↓
Interventions
       ↓
Simulation Results
```

Sensitive or unnecessary raw payload information should not be stored by default.

---

# API

The backend exposes REST APIs for the ThreatMind platform.

Planned endpoints include:

| Method | Endpoint                           | Purpose                         |
| ------ | ---------------------------------- | ------------------------------- |
| POST   | `/api/telemetry/upload`            | Upload telemetry                |
| GET    | `/api/network/state`               | Retrieve current network state  |
| GET    | `/api/forecast`                    | Retrieve future predictions     |
| GET    | `/api/trajectory`                  | Retrieve attack trajectories    |
| GET    | `/api/explanation/{prediction_id}` | Retrieve prediction explanation |
| POST   | `/api/simulation`                  | Run counterfactual simulation   |
| POST   | `/api/defense/compare`             | Compare defensive interventions |

Health endpoints:

```text
GET /
GET /health
```

API documentation is available through FastAPI during development.

---

# Installation

## Requirements

Recommended development environment:

* Windows / Linux
* Python 3.11
* PostgreSQL
* Git
* Node.js and npm
* Docker Desktop
* VS Code

---

## Clone the Repository

```bash
git clone https://github.com/<your-username>/ThreatMind.git
cd ThreatMind
```

---

## Create Python Virtual Environment

### Windows PowerShell

```powershell
python -m venv .venv
```

Activate:

```powershell
.venv\Scripts\Activate.ps1
```

---

## Install Backend Dependencies

```powershell
pip install -r requirements.txt
```

---

## Configure Environment Variables

Create:

```text
.env
```

Example:

```env
DATABASE_URL=postgresql+psycopg2://USERNAME:PASSWORD@localhost:5432/threatmind
TEST_DATABASE_URL=postgresql+psycopg2://USERNAME:PASSWORD@localhost:5432/threatmind_test
```

Never commit `.env` to GitHub.

Use `.env.example` for safe configuration templates.

---

# PostgreSQL Setup and Migrations

The backend uses PostgreSQL and the installed `psycopg2-binary` driver. The
development environment was checked with PostgreSQL 18.6. Create databases
only after confirming they do not already exist. From PowerShell, an authorized
PostgreSQL administrator can create a fresh application database and a
separate integration-test database:

```powershell
& 'C:\Program Files\PostgreSQL\18\bin\psql.exe' -U postgres -d postgres -c 'CREATE DATABASE threatmind;'
& 'C:\Program Files\PostgreSQL\18\bin\psql.exe' -U postgres -d postgres -c 'CREATE DATABASE threatmind_test;'
```

Replace the example role as appropriate. These commands create databases; they
do not reset or modify existing databases. Put credentials only in the local,
ignored `.env` file or the process environment, using placeholders from
`.env.example`.

For a **fresh** `threatmind` database, apply the schema:

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic current
.\.venv\Scripts\python.exe -m alembic heads
```

The original Alembic revision is empty; a later corrective revision creates
the current nine SQLAlchemy tables. Do not run that migration against a
pre-existing application database until its schema has been inspected and
compared. For a database that already contains the legacy schema, use the
separate adoption procedure below; do not run `alembic upgrade head` directly.
`create_tables.py` is a legacy `metadata.create_all` initializer for the
network models, not a substitute for migration history. Do not use
`alembic stamp head` to conceal a schema mismatch. Downgrade drops application
tables and is permitted only on disposable test infrastructure:

```powershell
.\.venv\Scripts\python.exe -m alembic downgrade c9023999874c
.\.venv\Scripts\python.exe -m alembic upgrade head
```

### Existing legacy database adoption

The legacy starting revision is `c9023999874c`; the current head is
`d34f61c2a809`. The existing `threatmind` database was inspected read-only.
Its nine application tables match ORM metadata except
`incidents.decision_basis`, which is `TEXT` instead of `JSONB`. At inspection,
there were no incident rows; the other application tables contained existing
network data. The application database was not changed.

The adoption mechanism is deliberately separate from published migrations.
It validates the actual database identity, starting revision, all nine
application tables, ORM schema diff, indexes, keys, constraints, defaults,
sequences, triggers, and dependent objects. It refuses any schema difference
other than the expected `decision_basis` type. It then locks the Alembic
version row and all nine tables, validates the data, and executes the explicit
transactional conversion:

```sql
ALTER TABLE public.incidents
ALTER COLUMN decision_basis TYPE JSONB
USING decision_basis::jsonb;
```

Only top-level JSON objects are compatible with the model's
`Mapped[dict[str, Any]]` type and its `.get(...)` consumers. The known numeric
decision fields, when present, must remain JSON numbers; keys are optional
because consumers use defaults, and unknown fields are preserved. SQL `NULL`,
empty text, invalid JSON, JSON `null`, arrays, scalars, wrong-typed decision
fields, and duplicate object keys are rejected without rewriting values. A
successful conversion preserves
SQL `NULL` as SQL `NULL` at the PostgreSQL cast level, but the managed column
is `NOT NULL`, so a legacy `NULL` row is rejected before conversion. JSONB
normalizes whitespace and object-key ordering and collapses duplicate keys;
duplicate keys are therefore rejected, and byte-for-byte text preservation
is not claimed. SQL `NULL` remains distinct from the JSON value `null`.

The mechanism verifies row counts, sequence state, normalized JSONB value
fingerprints, and the complete ORM schema before changing
`alembic_version` from `c9023999874c` to `d34f61c2a809`. The conversion and
revision update share one PostgreSQL transaction. If a check fails, the
transaction rolls back. The migration history is not edited or blindly
stamped.

Phase 2C created a local backup and restored it to the isolated
`threatmind_adoption_test` database. The adoption procedure completed there:
the test clone is at `d34f61c2a809`, all nine tables match ORM metadata, and
row counts, sequence state, and unaffected table-data fingerprints match the
application database. Health, readiness, and the read-only incident list API
also succeeded against staging. The original `threatmind` database remains at
`c9023999874c` with `decision_basis TEXT`. No application-database adoption
was run.

#### Backup and staging rehearsal

Use an existing secure PostgreSQL password file (`PGPASSFILE`); do not put a
password in a command, process argument, DSN, or log. Keep the backup outside
the repository in a user-restricted local directory. These PowerShell
commands illustrate the authorized backup and staging workflow; confirm
identities and verify that the staging database is absent before creating it.
Adjust the non-secret host and role values to the local configuration:

```powershell
$pgBin = 'C:\Program Files\PostgreSQL\18\bin'
$env:PGPASSFILE = Join-Path $env:APPDATA 'postgresql\pgpass.conf'
$backupDir = Join-Path $env:LOCALAPPDATA 'ThreatMind\backups'
New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
$backup = Join-Path $backupDir ('threatmind-before-adoption-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.dump')
$dsn = 'host=localhost port=5432 dbname=threatmind user=postgres'
& "$pgBin\pg_dump.exe" --no-password --format=custom --file $backup --dbname $dsn
if ($LASTEXITCODE -ne 0) { throw 'pg_dump failed; do not continue.' }
Get-FileHash -LiteralPath $backup -Algorithm SHA256
& "$pgBin\pg_restore.exe" --list $backup | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Backup archive validation failed.' }

$adminDsn = 'host=localhost port=5432 dbname=postgres user=postgres'
$adminDb = & "$pgBin\psql.exe" --no-password --dbname $adminDsn -Atc 'SELECT current_database()'
if ($adminDb.Trim() -ne 'postgres') { throw 'Unexpected database identity.' }
$exists = & "$pgBin\psql.exe" --no-password --dbname $adminDsn -Atc "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'threatmind_adoption_test')"
if ($exists.Trim() -ne 'f') { throw 'Staging database already exists; do not overwrite it.' }
& "$pgBin\psql.exe" --no-password --dbname $adminDsn -v ON_ERROR_STOP=1 -c 'CREATE DATABASE threatmind_adoption_test TEMPLATE template0'
if ($LASTEXITCODE -ne 0) { throw 'Staging database creation failed.' }

$stageDsn = 'host=localhost port=5432 dbname=threatmind_adoption_test user=postgres'
$stageDb = & "$pgBin\psql.exe" --no-password --dbname $stageDsn -Atc 'SELECT current_database()'
if ($stageDb.Trim() -ne 'threatmind_adoption_test') { throw 'Unexpected staging identity.' }
$stageTables = & "$pgBin\psql.exe" --no-password --dbname $stageDsn -Atc "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
if ($stageTables.Trim() -ne '0') { throw 'Staging database is not empty; do not restore.' }
& "$pgBin\pg_restore.exe" --no-password --exit-on-error --single-transaction --no-owner --dbname $stageDsn $backup
if ($LASTEXITCODE -ne 0) { throw 'Staging restore failed.' }
```

After restore, verify `current_database()` and revision
`c9023999874c`, compare pre-migration row counts, and run the complete adoption
checks on staging. With `DATABASE_URL` still configured for `threatmind`, run:

```powershell
.\.venv\Scripts\python.exe -m backend.schema_adoption --target staging
```

This command derives the staging URL from `DATABASE_URL` but verifies that the
connected database is exactly `threatmind_adoption_test`. It never uses
`alembic stamp` and does not change `threatmind`.

#### Future application adoption

Application adoption is a separate, explicitly authorized operation. Before
running it, take and verify a fresh backup, complete a staging restore and
adoption, compare all schema/data checks, and obtain developer authorization
for an application maintenance window. Stop application writers first: the
adoption takes `ACCESS EXCLUSIVE` locks on the version row and all nine
application tables. Then verify `DATABASE_URL` targets `threatmind` and run
only with that authorization:

```powershell
.\.venv\Scripts\python.exe -m backend.schema_adoption --target application --confirm-application-database-adoption
```

The command checks the connected database identity itself. Do not substitute
`alembic upgrade head`, `alembic stamp head`, or a manual `ALTER TABLE` on a
legacy database. If the transactional command fails, it leaves the legacy
schema and revision intact. If a committed adoption must later be reversed,
do not cast JSONB back to text or downgrade the published migration; restore
the verified backup into a separate database, validate it, and switch the
application only through a separately approved recovery procedure.

### SQLAlchemy Schema Inventory

The following is the current ORM metadata loaded by Alembic, not a claim about
the inaccessible live application database. The definitions are in
[backend/models/network.py](backend/models/network.py) and
[backend/models/incident.py](backend/models/incident.py).

| Table | Columns (type; `NOT NULL` unless marked `NULL`) | Keys, indexes, JSON |
|---|---|---|
| `network_sessions` | `id` integer PK; `source_ip`, `destination_ip` varchar(45); `source_port`, `destination_port` integer NULL; `protocol` varchar(20) NULL; `start_time` timestamp; `end_time` timestamp NULL; `duration` float NULL; `packets`, `bytes_transferred` integer NULL; `tcp_flags` varchar(50) NULL; `created_at` timestamp | No other indexes or unique constraints |
| `network_events` | `id` integer PK; `session_id` integer NULL; `event_type` varchar(100); `timestamp` timestamp; `source_ip`, `destination_ip` varchar(45) NULL; `features` JSONB NULL; `created_at` timestamp | FK `session_id` → `network_sessions.id`; no ORM relationship or index |
| `network_states` | `id` integer PK; `timestamp` timestamp; `window_size_seconds`, `node_count`, `edge_count` integer; `state_features` JSONB NULL; `anomaly_score` float NULL; `created_at` timestamp | No other indexes or unique constraints |
| `predictions` | `id` integer PK; `state_id` integer NULL; `prediction_time` timestamp; `horizon` integer; `predicted_class` varchar(100); `probability` float; `model_name` varchar(100) NULL; `model_version` varchar(50) NULL; `explanation` JSONB NULL; `created_at` timestamp | FK `state_id` → `network_states.id`; no ORM relationship or index |
| `attack_trajectories` | `id` integer PK; `prediction_id` integer NULL; `trajectory_index` integer; `probability` float; `trajectory` JSONB; `attack_stage` varchar(100) NULL; `created_at` timestamp | FK `prediction_id` → `predictions.id`; no ORM relationship or index |
| `interventions` | `id` integer PK; `name`, `intervention_type` varchar(100); `target` varchar(255); `operational_cost`, `service_disruption` float; `description` text NULL; `created_at` timestamp | No other indexes or unique constraints |
| `simulation_results` | `id` integer PK; `intervention_id` integer; `baseline_risk`, `simulated_risk`, `risk_reduction`, `defense_score` float; `simulated_state` JSONB NULL; `created_at` timestamp | FK `intervention_id` → `interventions.id`; no ORM relationship or index |
| `incidents` | `id` integer PK; `incident_id` varchar(100); `timestamp` float; `status` varchar(30); `created_at`, `updated_at` timestamp with time zone; `risk_level` varchar(30); `peak_attack_probability` float; `peak_horizon` integer; `attack_category` varchar(100); `recommended_intervention`, `decision_basis`, `mitre_techniques`, `uncertainties`, `evidence` JSONB | Unique index on `incident_id`; indexes on `timestamp` and `status` |
| `incident_lifecycle` | `id` integer PK; `incident_id` varchar(100); `status` varchar(30); `timestamp` timestamp with time zone | Index on `incident_id`; no FK to `incidents` in the current model |

All primary keys are auto-incrementing integers. The ORM's `default=...`
values (`window_size_seconds=5`, node/edge counts `0`, intervention costs
`0`, and timestamps) are Python-side defaults; the migration does not add
server defaults. The current model metadata contains no `graph_snapshots`,
`soc_analysis_results`, or `mitre_techniques` table. Timestamp columns are
timezone-naive for network/prediction tables and timezone-aware for incidents.

## PostgreSQL Integration Tests

Integration tests require a pre-created, dedicated PostgreSQL database whose
name ends in `_test`. The fixture rejects non-PostgreSQL URLs and unsafe
database names, applies Alembic migrations to that test database, and rolls
back each test's data transaction. It does not create, drop, or reset a
database. Set `TEST_DATABASE_URL` locally:

```powershell
$env:TEST_DATABASE_URL = 'postgresql+psycopg2://USERNAME:PASSWORD@localhost:5432/threatmind_test'
.\.venv\Scripts\python.exe -m pytest -m integration -q
```

Keep `DATABASE_URL` configured for the application database, and never point
`TEST_DATABASE_URL` at that same database. A missing test database or
unavailable credentials are blockers; the fixture does not silently fall back
to SQLite.

## Model and Dataset Artifacts

Serialized models and processed data are intentionally ignored by Git. The
versioned [artifact manifest](backend/artifact_manifest.json) records the
current local SHA-256, byte size, Git tracking state, role, producing and
consuming modules, feature schema, and required/optional status for each
catalogued artifact. Verify without training or loading serialized objects:

```powershell
.\.venv\Scripts\python.exe -m backend.artifacts verify
```

Exit code `0` means all required artifacts match; `1` means a required file is
missing or differs; `2` means manifest/configuration validation failed. A
custom root must preserve the manifest's relative `models\` and `data\` paths:

```powershell
$env:THREATMIND_ARTIFACT_ROOT = 'D:\approved-threatmind-artifacts'
.\.venv\Scripts\python.exe -m backend.artifacts verify
```

Restore files only from an approved, trusted local copy; no artifact hosting
URL or external distribution service is configured. The manifest hashes were
recorded from this workspace and detect later changes, but do not independently
authenticate the original source of ignored model files. Do not load a
serialized artifact from an unverified source. No model was retrained or
changed for this phase. No model release identifier or dataset version metadata
was present, so the manifest's artifact `version` fields are `null`.

The primary inference requirements are the LSTM checkpoint and scaler,
probability/category estimators, twelve horizon calibrators, historical
five-second labeled states, and graph dataset. Delta-LSTM, baseline classifiers,
and temporal GNN artifacts are marked optional/experimental in the manifest.
The API distinguishes liveness (`/`), database connectivity (`/health`), and
database plus integrity of required inference artifacts (`/ready`). The CLI
verifier does not deserialize model files; inference loaders check checkpoint
architecture and feature dimensions before use. Missing, modified, or
incompatible required artifacts produce an explicit unavailable response;
no fake inference result is substituted.

### Dataset inventory observed in this workspace

These files are local, ignored data; sizes and counts are an inventory snapshot,
not a promise that every checkout includes them. The CIC-IDS2017 dataset is
identified in this repository, but its source URL and redistribution/license
terms are not recorded here. Verify the source terms before redistributing any
dataset.

| Dataset | Path | Observed size / rows | Schema and role | Producer / consumer; requirement |
|---|---|---:|---|---|
| CIC-IDS2017 Friday PCAP | `data/raw/cicids2017/pcap/Friday-WorkingHours.pcap` | 8,839,309,056 bytes; packet count not scanned | Raw packet source; not hashed due to size | External CIC-IDS2017 input to `preprocessing/temporal/build_states_from_pcap.py` and `graph/graph_sequence_builder.py`; regeneration input |
| CIC-IDS2017 source archives | `data/raw/cicids2017/GeneratedLabelledFlows.zip`; `MachineLearningCSV.zip` | 283,876,488; 235,102,953 bytes | Original dataset archives; accompanied by source `.md5` files | External source files; archive extraction / regeneration only |
| Daily CIC-IDS2017 flow CSVs | `data/raw/cicids2017/*-WorkingHours*.csv` | Eight files; per-file details below | Raw flow exports | Consumed by `preprocessing/cicids2017/dataset_builder.py`; regeneration input |
| Combined flow table | `data/processed/cicids2017/cicids2017_combined.csv` | 915,251,547 bytes; 2,634,984 rows | 78 flow fields plus `Label`; SHA-256 is in the manifest | Produced by `preprocessing/cicids2017/dataset_builder.py`; consumed by `state_features.py`, `network_state.py`, and `ml_dataset.py`; rebuild input |
| Selected flow features | `data/processed/cicids2017/threatmind_state_features.csv` | 366,950,249 bytes; 2,634,984 rows | 21 flow features plus `Label` | Produced by `preprocessing/cicids2017/state_features.py`; downstream ML/evaluation input |
| Aggregated network windows | `data/processed/cicids2017/threatmind_network_states.csv` | 803,406 bytes; 2,635 rows | 34 window/aggregate columns; windows are ordered from flow data, not verified packet-clock timestamps | Produced by `preprocessing/cicids2017/network_state.py`; consumed by `forecasting/baselines/network_state_dataset.py` |
| Forecasting transitions | `data/processed/cicids2017/forecasting/X.csv`, `y.csv`, `transition_indices.csv` | 633,941; 633,941; 26,780 bytes; 2,633 transitions | 20 state features for each side of a transition plus current/next window indices | Produced from network windows by `forecasting/baselines/network_state_dataset.py`; baseline/evaluation input |
| Friday temporal states | `data/processed/threatmind_friday_temporal_states.csv` | 1,656,813 bytes; 5,760 rows | Timestamp, window size, and 26 state features; five-second sequence | Produced by `preprocessing/temporal/build_states_from_pcap.py`; input to Friday labeling and graph construction |
| Friday labeled states | `data/processed/threatmind_friday_labeled_states.csv` | 1,827,969 bytes; 5,760 rows | 26 state features, window size, timestamp, label and UTC fields; BENIGN 4,243, Bot 721, PortScan 555, DDoS 241 | Produced by `preprocessing/temporal/label_friday_states.py`; consumed by historical inference and `models/world_model/create_sequences.py` |
| Next-state transitions | `data/processed/threatmind_next_state_dataset.csv` | 1,733,472 bytes; 5,730 rows | Current state, target label, and target timestamp; derived from contiguous five-second labeled states | Produced by `preprocessing/temporal/build_next_state_dataset.py`; consumed by forecasting baselines and evaluation |
| LSTM sequence arrays | `data/processed/lstm_world_model_sequences.npz`; `data/processed/lstm_delta_world_model_sequences.npz` | 1,079,374; 1,862,034 bytes | 26-feature world-model/delta training and evaluation arrays; not needed by inference | Produced by the world-model sequence builders; consumed by LSTM training/evaluation |
| Graph snapshots and sequences | `data/processed/graphs/friday_graph_snapshots.jsonl`; `friday_graph_sequences.jsonl` | 175,613,074; 10,134,094,417 bytes | Graph producer intermediates; sequence JSONL was not hashed or rescanned | Produced by `graph/graph_sequence_builder.py`; consumed by `graph_experiment/dataset.py` and graph APIs |
| Graph model dataset | `data/processed/graphs/graph_sequence_dataset.npz` and `graph_sequence_dataset_metadata.json` | 5,101,032; 2,546 bytes | 5,760 graph snapshots; 17 node, 11 edge, 10 graph features; sequence length 60; train/validation/test counts 3,378/804/745 | Produced by `graph_experiment/dataset.py`; consumed by `counterfactual/graph_simulator.py` and temporal GNN inference |
| CIC-IDS2017 ML split | `data/processed/cicids2017/ml/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` | 2,016,638 train and 504,160 test rows | 78 input features and one binary target; train/test class counts below | Produced by `preprocessing/cicids2017/ml_dataset.py`; consumed by `forecasting/baselines/cicids_random_forest.py` |
| Evaluation outputs | `evaluation/results/` | Multiple small reports | Metrics, histories, and predictions; outputs, not source datasets | Produced by evaluation scripts; not runtime inputs |

The eight raw flow CSVs have these observed row counts and byte sizes:

| File | Bytes | Rows |
|---|---:|---:|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 77,123,859 | 225,745 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 76,906,168 | 286,467 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 58,316,725 | 191,033 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 176,927,918 | 529,918 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 83,102,436 | 288,602 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 52,023,263 | 170,366 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 135,078,995 | 445,909 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 225,166,395 | 692,703 |

Observed combined-flow label counts are BENIGN 2,183,598; DoS Hulk 174,324;
DDoS 128,019; PortScan 114,526; DoS GoldenEye 10,286; FTP-Patator 5,933;
DoS slowloris 5,385; DoS Slowhttptest 5,228; SSH-Patator 3,545; Bot 1,950;
Web Attack � Brute Force 1,470; Web Attack � XSS 652; Infiltration 36;
Web Attack � Sql Injection 21; and Heartbleed 11. Several Web Attack labels
contain the Unicode replacement character in the local CSV; the original
label text was not reconstructed.
The stratified ML split has 1,676,045 benign and 340,593 attack training rows,
and 419,012 benign and 85,148 attack test rows (target 0=BENIGN, 1=ATTACK).
The forecasting split has 2,633 rows and 20 features in each of `X.csv` and
`y.csv`, with matching transition indices.

SHA-256 values for catalogued model and dataset files are in the manifest.
The 8.84-GB PCAP, 10.13-GB graph sequence JSONL, and large ML split CSVs are
not part of the default hash-verification command. Processed data and model
artifacts are ignored by `.gitignore`; `calibration_parameters.csv` is tracked.
The manifest itself is tracked. Artifact producers and consumers are listed
per entry there.

---

# Running the Backend

From the project root:

```powershell
uvicorn backend.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Health check:

```text
http://127.0.0.1:8000/health
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

# Running the Frontend

After the React application is initialized:

```powershell
cd frontend
npm ci
npm run dev
```

The frontend development server will normally be available at:

```text
http://localhost:5173
```

---

# Development

ThreatMind is being developed incrementally.

The development principle is:

```text
Real Data
   ↓
Real Processing
   ↓
Real Model
   ↓
Real Prediction
   ↓
Real Simulation
   ↓
Real Dashboard
```

Mock predictions should not be presented as real model results.

Where a component is still under development, the implementation and UI should clearly distinguish between:

* implemented functionality
* experimental functionality
* planned functionality

---

# Model Development

The model-development pipeline will initially establish classical baselines before moving toward the full temporal graph world model.

Planned progression:

```text
Random Forest
     ↓
Logistic Regression
     ↓
LSTM / GRU
     ↓
Temporal Graph Model
     ↓
Probabilistic World Model
     ↓
Multi-Step Rollout
```

Models will be evaluated using time-aware data splitting to reduce temporal leakage.

---

# Evaluation

ThreatMind will evaluate both predictive performance and usefulness for defense planning.

## Classification / Prediction Metrics

Potential metrics include:

* Precision
* Recall
* F1-score
* Macro F1
* Confusion Matrix
* Top-1 accuracy
* Top-3 accuracy

## Temporal Evaluation

Forecasting performance will also be evaluated across prediction horizons.

Example:

```text
Horizon 1
Horizon 2
Horizon 3
...
Horizon K
```

The objective is to understand how prediction quality changes as the system forecasts further into the future.

## Counterfactual Evaluation

The defense simulator will evaluate:

```text
Risk Before Intervention
Risk After Intervention
Risk Reduction
Operational Cost
Service Disruption
```

No performance numbers will be claimed until they are obtained experimentally.

---

# Ablation Study

The project will compare increasingly sophisticated model configurations.

A planned comparison is:

```text
Random Forest
     ↓
LSTM
     ↓
Temporal Model
     ↓
Temporal GNN
     ↓
Full ThreatMind World Model
```

This allows the contribution of temporal modeling, graph modeling, and probabilistic trajectory generation to be investigated independently.

---

# Security

ThreatMind is designed as a **decision-support and simulation system**.

The counterfactual engine should operate on simulated copies of network states.

The system should not automatically perform real-world network blocking or host isolation without explicit authorization and appropriate operational safeguards.

Security considerations include:

* API authentication
* Role-based access control
* Secure configuration
* Database access control
* Audit logging
* Input validation
* Model endpoint protection
* Avoiding unnecessary storage of raw payloads
* Secure handling of credentials
* Simulation isolation

---

# Testing

Testing will cover individual components and complete workflows.

Copy `.env.example` to `.env` and replace its placeholders for local database use.
Database-dependent API startup requires `DATABASE_URL`; importing backend modules
does not connect to PostgreSQL. Incident integration tests require a separate
PostgreSQL database whose name ends in `_test`. Create that database explicitly
before configuring `TEST_DATABASE_URL`; the fixture applies Alembic migrations
to that database and rolls back each test's data transaction.

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not integration" -q
.\.venv\Scripts\python.exe -m pytest -m integration -q
.\.venv\Scripts\python.exe -m pytest -q --tb=short
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m backend.artifacts verify
Set-Location frontend
npm run lint
npm run build
```

Never point `TEST_DATABASE_URL` at the application database. The test fixture
rejects the application database name and does not create, drop, or modify
application tables. PostgreSQL integration tests skip when no dedicated test
URL is configured; they do not fall back to SQLite.

## Unit Tests

Examples:

```text
PCAP parser
Feature extraction
Temporal state generation
Graph construction
Prediction formatting
Intervention logic
```

## Integration Tests

Examples:

```text
Telemetry → Database
Database → Prediction
Prediction → Trajectory
Trajectory → Simulation
Simulation → API
API → Dashboard
```

## Model Tests

Examples:

```text
Input shape validation
Output probability validation
Temporal consistency
Rollout stability
```

---

# Deployment

## Local Development

Docker Compose can provide:

```text
ThreatMind
├── FastAPI
├── PostgreSQL
└── Redis
```

The React frontend can run independently during development.

---

## Advanced Architecture

A future deployment architecture can evolve toward:

```text
Network
   ↓
Telemetry
   ↓
Kafka / Streaming Layer
   ↓
Stream Processing
   ↓
Feature Extraction
   ↓
ML Inference
   ↓
ThreatMind World Model
   ↓
PostgreSQL / Graph Storage
   ↓
API Gateway
   ↓
SOC Dashboard
```

GPU acceleration can be introduced when model complexity and workload require it.

---

# Development Roadmap

## Phase 1 — Foundation

* [x] Create repository
* [x] Python environment
* [x] FastAPI backend
* [x] Health endpoint
* [ ] PostgreSQL integration
* [ ] Database models
* [ ] Environment configuration

## Phase 2 — Data Pipeline

* [ ] Dataset acquisition
* [ ] PCAP ingestion
* [ ] Flow extraction
* [ ] Data cleaning
* [ ] Feature engineering
* [ ] Processed dataset generation

## Phase 3 — Temporal Modeling

* [ ] Temporal window generation
* [ ] Network state representation
* [ ] Baseline models
* [ ] Time-aware evaluation
* [ ] Forecasting API

## Phase 4 — Dynamic Graph

* [ ] Network graph construction
* [ ] Node features
* [ ] Edge features
* [ ] Temporal graph representation
* [ ] Graph analysis

## Phase 5 — Temporal World Model

* [ ] Temporal GNN
* [ ] State transition modeling
* [ ] Probabilistic predictions
* [ ] Multi-step rollout
* [ ] Trajectory storage

## Phase 6 — Cybersecurity Intelligence

* [ ] MITRE ATT&CK mapping
* [ ] Prediction explanations
* [ ] Evidence generation
* [ ] Risk scoring

## Phase 7 — Counterfactual Engine

* [ ] Intervention representation
* [ ] Block IP simulation
* [ ] Block port simulation
* [ ] Host isolation
* [ ] Connection disabling
* [ ] Network segmentation
* [ ] Counterfactual rollout

## Phase 8 — Defense Optimization

* [ ] Risk reduction calculation
* [ ] Operational cost modeling
* [ ] Service disruption modeling
* [ ] Defense scoring
* [ ] Intervention ranking

## Phase 9 — SOC Dashboard

* [ ] Network graph visualization
* [ ] Current network state
* [ ] Future trajectories
* [ ] Risk visualization
* [ ] MITRE view
* [ ] Explainability view
* [ ] Counterfactual comparison
* [ ] Defense recommendations

## Phase 10 — Streaming and Deployment

* [ ] Simulated telemetry stream
* [ ] Real-time inference
* [ ] Redis integration
* [ ] Docker Compose
* [ ] Authentication
* [ ] RBAC
* [ ] Audit logging
* [ ] End-to-end testing

---

# Research Direction

ThreatMind explores the intersection of:

* Cybersecurity
* Network intrusion detection
* Temporal machine learning
* Graph neural networks
* Probabilistic modeling
* Predictive analytics
* Counterfactual reasoning
* Decision support
* MITRE ATT&CK

The central research direction is:

> **Can a learned model of network evolution be used not only to predict future attack behavior, but also to compare hypothetical defensive interventions before they are applied?**

---

# Future Extensions

Potential extensions include:

* Larger network environments
* Additional cybersecurity datasets
* Online model updating
* Continual learning
* Advanced temporal graph architectures
* Reinforcement-learning-based defense planning
* Digital-twin-style network simulation
* Multi-agent attack simulation
* Real SOC integrations
* Automated threat-intelligence enrichment
* Advanced graph databases
* Distributed inference
* GPU-accelerated world models

These are future directions and are not necessarily part of the current implementation.

---

# Team

ThreatMind follows a modular team structure covering:

* Data Engineering
* Machine Learning
* Graph / AI Engineering
* Cybersecurity
* Backend Engineering
* Frontend Engineering

Each module can be developed independently while communicating through defined APIs and data schemas.

---

# Project Status

🚧 **Active Development**

Current implementation:

```text
Foundation
    ↓
FastAPI Backend              ✅
PostgreSQL Setup             🔄
Database Architecture        🔄
PCAP Pipeline                ⏳
Temporal Modeling            ⏳
Dynamic Graph                ⏳
World Model                  ⏳
Attack Trajectories          ⏳
MITRE Mapping                ⏳
Explainability               ⏳
Counterfactual Simulation    ⏳
Defense Optimization         ⏳
SOC Dashboard                ⏳
Real-Time Streaming          ⏳
```

The project will progressively replace each planned component with tested, working implementations.

---

# Design Principle

ThreatMind is built around a simple progression:

```text
DETECT
   ↓
UNDERSTAND
   ↓
PREDICT
   ↓
SIMULATE
   ↓
COMPARE
   ↓
DEFEND
```

The long-term objective is to move cybersecurity decision-making from:

```text
"What is happening?"
```

toward:

```text
"What is likely to happen next?"
```

and ultimately:

```text
"What can we do now to reduce the future risk?"
```

---

# License

License information will be added as the project reaches its intended release stage.

---

## ThreatMind

**Predict the threat. Simulate the future. Choose the defense.**
