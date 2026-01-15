import time
import logging
import pandas as pd
import numpy as np
from RotmanInteractiveTraderApi import (
    RotmanInteractiveTraderApi,
    OrderAction,
    OrderType
)
from settings import settings

api = RotmanInteractiveTraderApi(
        api_key=settings["api_key"], api_host=settings["api_host"]
)
api.place_order('DDD', OrderType.MARKET, 40_000, OrderAction.BUY)
api.place_order('AAA', OrderType.MARKET, 40_000, OrderAction.SELL)
