from typing import Optional, Callable, Any
import os
import copy
import json
import numbers

class JsonLogger:
    def __init__(self, path: str, 
            filter_fn: Optional[Callable[[str,Any],bool]]=None):
        if filter_fn is None:
            filter_fn = lambda k,v: isinstance(v, numbers.Number)

        # default to append mode
        self.path = path
        self.filter_fn = filter_fn
        self.file = None
        self.last_log = None
    
    def start(self):
        # Scan backwards in binary mode so recovery works identically on LF and CRLF files.
        if os.path.exists(self.path):
            with open(self.path, 'rb+') as bf:
                bf.seek(0, os.SEEK_END)
                pos = bf.tell()
                while pos > 0:
                    pos -= 1
                    bf.seek(pos, os.SEEK_SET)
                    if bf.read(1) == b'\n':
                        break
                else:
                    pos = -1

                last_line_end = pos + 1 if pos >= 0 else 0
                if last_line_end > 0:
                    scan = pos
                    while scan > 0:
                        scan -= 1
                        bf.seek(scan, os.SEEK_SET)
                        if bf.read(1) == b'\n':
                            last_line_start = scan + 1
                            break
                    else:
                        last_line_start = 0

                    bf.seek(last_line_start, os.SEEK_SET)
                    last_line = bf.read(last_line_end - last_line_start).decode('utf-8').strip()
                    if last_line:
                        self.last_log = json.loads(last_line)

                # remove any trailing incomplete line
                bf.seek(last_line_end, os.SEEK_SET)
                bf.truncate()

        # use line buffering with canonical LF newlines across platforms
        self.file = open(self.path, 'a', buffering=1, encoding='utf-8', newline='\n')
    
    def stop(self):
        self.file.close()
        self.file = None
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
    
    def log(self, data: dict):
        filtered_data = dict(
            filter(lambda x: self.filter_fn(*x), data.items()))
        # save current as last log
        self.last_log = filtered_data
        for k, v in filtered_data.items():
            if isinstance(v, numbers.Integral):
                filtered_data[k] = int(v)
            elif isinstance(v, numbers.Number):
                filtered_data[k] = float(v)
        buf = json.dumps(filtered_data)
        # ensure one line per json
        buf = buf.replace('\n','') + '\n'
        self.file.write(buf)
    
    def get_last_log(self):
        return copy.deepcopy(self.last_log)
