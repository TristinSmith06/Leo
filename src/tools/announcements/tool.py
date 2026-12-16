from tools.announcements.announcementCache import get_cached_announcements_content
from langchain_core.tools import tool


@tool
def get_most_recent_announcements() -> dict:
    """
    Get the content from TJ's announcements cache
    """

    print("Called announcements tool")

    return get_cached_announcements_content()
