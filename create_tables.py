from backend.database import Base, get_engine
from backend.models import (
    NetworkSession,
    NetworkEvent,
    NetworkState,
    Prediction,
    AttackTrajectory,
    Intervention,
    SimulationResult,
)

def main() -> None:
    print("Creating ThreatMind database tables...")

    Base.metadata.create_all(bind=get_engine())

    print("Database tables created successfully!")


if __name__ == "__main__":
    main()