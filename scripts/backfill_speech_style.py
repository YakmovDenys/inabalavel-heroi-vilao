#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re

from text_game_engine.persistence.sqlalchemy import (
    build_engine,
