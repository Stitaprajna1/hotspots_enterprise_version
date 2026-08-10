import logging
import sys


def get_logger(name='ml_service'):
    if name is None:
        name = __name__
    
    logger = logging.getLogger(name)

    def _wrap_with_stack_trace(level_func):
        def wrapper(msg, *args, **kwargs):
            if 'exc_info' not in kwargs and sys.exc_info():
                level_func['exc_info'] = True
            level_func(msg, *args, **kwargs)
        return wrapper
        
    logger.critical = _wrap_with_stack_trace(logger.critical)
    logger.error = _wrap_with_stack_trace(logger.error)

    return logger