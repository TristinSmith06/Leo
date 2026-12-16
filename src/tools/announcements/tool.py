from tools.announcements.announcementCache import get_cached_announcements_content
from tools.announcements.announcementExtraction import get_latest_announcement_content
from langchain_core.tools import tool


@tool
def get_most_recent_announcements() -> dict:
    """
    Get the content from TJ's announcements cache
    """

    print("Called announcements tool")

    # return get_cached_announcements_content()
    return get_cached_announcements_content()

def anc_test() -> dict:
    """
    Get the content from TJ's announcements cache
    """
    
    print("Called announcements tool")
    
    # return get_cached_announcements_content()
    return get_cached_announcements_content()

if __name__ == '__main__':
    print(anc_test())
    # print(get_cached_announcements_content())