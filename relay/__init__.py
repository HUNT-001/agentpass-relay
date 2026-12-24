"""AgentPass Relay: a crew of agents that pays vendor invoices, each holding only the authority it was handed."""
import warnings

warnings.filterwarnings("ignore", message=".*starlette.testclient.*")  # printed on every run otherwise
