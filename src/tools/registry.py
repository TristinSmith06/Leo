from tools.rag.tool import rag_search
from tools.announcements.tool import get_most_recent_announcements


ALL_TOOLS = [
    rag_search,
    get_most_recent_announcements
]