from scraper import build_webscrape_dir
from raw_data_ingester import parse_raw_data

if __name__ == '__main__':
    build_webscrape_dir()
    parse_raw_data()