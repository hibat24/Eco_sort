import html.parser

class Q(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []  # (tag, line)
    def handle_starttag(self, tag, attrs):
        void = {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}
        if tag not in void:
            self.stack.append((tag, self.getpos()[0]))
    def handle_endtag(self, tag):
        line = self.getpos()[0]
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()
        else:
            print("MISMATCH close", tag, "at line", line, "stack-tail", self.stack[-5:])

p = open(r"c:\Users\HP\Eco_sort\frontend\index.html", encoding="utf-8").read()
parser = Q()
parser.feed(p)
print("UNCLOSED:", parser.stack)