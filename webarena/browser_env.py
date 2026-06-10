"""webagent_rl_plus/env/browser_env.py
Общие константы для браузерных сред (MiniWob++ / WebArena).

Вынесены из train_miniwob.py (строка 290) для переиспользования.
MiniWob продолжит работать — он использует свои inline-определения.
"""

ACTION_CLICK  = 0
ACTION_TYPE   = 1
ACTION_SCROLL = 2
ACTION_SELECT = 3

ACTION_NAMES = {0: "click", 1: "type", 2: "scroll", 3: "select"}
N_ACTION_TYPES = 4

INTERACTIVE_ROLES = {
    "button", "link", "textbox", "searchbox", "combobox",
    "checkbox", "radio", "option", "menuitem", "tab",
    "switch", "spinbutton", "slider", "cell", "gridcell",
    "treeitem", "menuitemcheckbox", "menuitemradio",
}

INCLUDE_IF_NAMED = {"generic", "group", "listitem", "heading", "img"}

TEXT_INPUT_ROLES = {"textbox", "searchbox", "input", "combobox", "textarea"}
