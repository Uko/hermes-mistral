"""Bounded, content-safe diagnostics for the two bridge stderr streams.

Never persist arbitrary subprocess output: it can contain credentials or conversation.
Only fixed allowlisted classifications leave memory.
"""
import base64
from collections import deque
import datetime
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid

_CLASSES=('HistoryError','ContextError','ValidationError','AttributeError','ValueError','TypeError','PermissionError','FileNotFoundError','ModuleNotFoundError','ImportError','RuntimeError','OSError','TimeoutError','AssertionError','KeyError')
_REASONS=('unsupported tool call','unsupported history role','unsupported message fields','unsupported message content','invalid tool call','invalid tool function','invalid tool arguments','unmatched tool result','incomplete tool calls','incomplete previous tool calls','history must be an array','history requires system prompt','Vibe version not reviewed')
_MAX_EVENTS=256

def classify(line):
    source='runner'
    if line.startswith('VIBE_ACP_STDERR:'):
        source='vibe-acp'
        try: line=base64.b64decode(line.partition(':')[2].strip(),validate=True).decode('utf-8','replace')
        except (ValueError, UnicodeError): line=''
    found=next((name for name in _CLASSES if re.search(r'(?<![A-Za-z_])'+name+r'(?=\s*:)',line)),None)
    reason=next((s for s in _REASONS if s in line),None)
    location=re.search(r'File "\/project\/vibe_bridge\/(vibe_import\.py|context_handoff\.py|container_runner\.py|launcher\.py|policy\.py|fixed_relay\.py)", line ([0-9]{1,6})',line)
    return source,found,reason,len(line.encode('utf-8','replace')),location.group(1) if location else None,int(location.group(2)) if location else None

class DiagnosticSink:
    def __init__(self):
        from hermes_constants import get_hermes_home
        self.directory=Path(get_hermes_home())/'storage'/'hermes-vibe-bridge'/'diagnostics'
        self.path=None
        self.count=0
        self.tail=deque(maxlen=16)
    def record(self,line):
        source,kind,reason,size,filename,line_number=classify(line)
        if self.path is None:
            self.directory.mkdir(parents=True,exist_ok=True,mode=0o700)
            os.chmod(self.directory,0o700)
            cutoff=time.time()-7*24*60*60
            entries=[]
            for file in self.directory.glob('stderr-*.jsonl'):
                if not re.fullmatch(r'stderr-[0-9a-f]{32}\.jsonl',file.name):continue
                try:
                    metadata=file.lstat()
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid!=os.getuid():continue
                    if metadata.st_mtime < cutoff:file.unlink()
                    else:entries.append((metadata.st_mtime,file))
                except FileNotFoundError:pass
            for _,file in sorted(entries)[:-99]:
                try:file.unlink()
                except FileNotFoundError:pass
            self.path=self.directory/('stderr-'+uuid.uuid4().hex+'.jsonl')
        event={'time':datetime.datetime.now(datetime.UTC).isoformat(),'source':source,'exception':kind,'reason':reason,'bytes_observed':size,'file':filename,'line':line_number}
        if self.count >= _MAX_EVENTS - self.tail.maxlen:
            self.tail.append(event)
        else:
            self._write(event)

    def finish(self):
        while self.tail:
            self._write(self.tail.popleft())

    def _write(self,event):
        flags=os.O_WRONLY|os.O_APPEND|os.O_CREAT|getattr(os,'O_NOFOLLOW',0)
        fd=os.open(self.path,flags,0o600)
        with os.fdopen(fd,'a',encoding='utf-8') as f:f.write(json.dumps(event,separators=(',',':'))+'\n')
        self.count+=1
