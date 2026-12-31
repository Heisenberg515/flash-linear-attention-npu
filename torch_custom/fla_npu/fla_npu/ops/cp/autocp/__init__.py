"""Auto CP 决策器。

`decide(...)` 给出「是否开卡内 CP、切成几段」的建议，最终决定权在框架（F6）。
未标定时回落启发式，标定系数放 `coefs/<soc>.csv`（每行 `name,a,b,c`）。
"""

from .decision import AutoCPAdvice, decide

__all__ = ["AutoCPAdvice", "decide"]
