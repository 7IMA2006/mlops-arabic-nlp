"""Per-process bounded operational counters. Never records text or scores."""
from collections import defaultdict
import threading

class Metrics:
    def __init__(self):
        self.lock=threading.Lock()
        self.counts=defaultdict(int)
        self.seconds=defaultdict(float)

    def observe(self,route,status,seconds):
        route=route if route in {'/health','/predict','/metrics'} else 'other'
        status=str(status) if type(status) is int and 100<=status<=599 else 'other'
        with self.lock:
            self.counts[route,status]+=1
            self.seconds[route]+=max(0,seconds)

    def render(self):
        with self.lock:
            lines=['# TYPE enlp_http_requests_total counter']
            for (route,status),count in sorted(self.counts.items()):
                lines.append(f'enlp_http_requests_total{{route="{route}",status="{status}"}} {count}')
            lines.append('# TYPE enlp_http_duration_seconds_sum counter')
            for route,total in sorted(self.seconds.items()):
                lines.append(f'enlp_http_duration_seconds_sum{{route="{route}"}} {total:.6f}')
        return '\n'.join(lines)+'\n'
