# api/middleware.py
from fastapi import Request
import time
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NeuralAPIMiddleware:
    def __init__(self):
        self.request_log = []
        self.max_log_size = 1000
    
    async def __call__(self, request: Request, call_next):
        start_time = time.time()
        
        client_ip = request.client.host
        request_path = request.url.path
        
        response = await call_next(request)
        
        process_time = time.time() - start_time
        
        log_entry = {
            'timestamp': time.time(),
            'client_ip': client_ip,
            'path': request_path,
            'method': request.method,
            'status_code': response.status_code,
            'process_time': process_time
        }
        
        self.request_log.append(log_entry)
        
        if len(self.request_log) > self.max_log_size:
            self.request_log = self.request_log[-self.max_log_size:]
        
        logger.info(f"{request.method} {request_path} - {response.status_code} - {process_time:.3f}s")
        
        response.headers["X-Process-Time"] = str(process_time)
        
        return response
    
    def get_request_stats(self) -> Dict[str, Any]:
        if not self.request_log:
            return {}
        
        recent_logs = self.request_log[-100:]
        
        avg_process_time = np.mean([log['process_time'] for log in recent_logs])
        status_codes = {}
        
        for log in recent_logs:
            code = log['status_code']
            status_codes[code] = status_codes.get(code, 0) + 1
        
        return {
            'total_requests': len(self.request_log),
            'recent_requests': len(recent_logs),
            'average_process_time': avg_process_time,
            'status_code_distribution': status_codes
        }