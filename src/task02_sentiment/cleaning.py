"""Versioned conservative cleaning; original text must be retained by callers."""
import html
import re
from html.parser import HTMLParser

VERSION = 'sentiment-clean-v1'

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
    def handle_data(self, data):
        self.parts.append(data)
    def handle_starttag(self, tag, attrs):
        self.parts.append(' ')
    def handle_endtag(self, tag):
        self.parts.append(' ')

def clean(text, dataset):
    if dataset == 'sst2':
        return text.strip()
    parser = TextExtractor()
    parser.feed(text)
    parser.close()
    return re.sub(r'\s+', ' ', html.unescape(''.join(parser.parts))).strip()
