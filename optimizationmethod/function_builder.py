import numpy as np
import re

class FunctionBuilder:
    @staticmethod
    def build(expression_text):
        expr = expression_text.replace('^', '**')
        expr = re.sub(r'x(\d+)', r'x[\1]', expr)
        
        safe_dict = {
            'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
            'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt,
            'pi': np.pi, 'e': np.e, 'abs': np.abs
        }
        
        def func(x):
            local_dict = {'x': x}
            try:
                return eval(expr, {"__builtins__": {}}, {**safe_dict, **local_dict})
            except Exception as e:
                raise ValueError(f"Ошибка вычисления функции: {e}")
                
        return func


