# -*- coding: utf-8 -*-
"""《三国志14》内置呼吸立绘 RDB/G1T/BC3 导入引擎。"""
from src.importer.bc3_codec import decode_bc3, encode_bc3, parse_g1t, replace_g1t_texture
from src.importer.rdb_writer import (
    import_external_pristine_backup,
    import_portrait_set,
    import_portrait_sets,
    rebase_pristine_backup,
    recover_backup_from_gaps,
    restore_all_portraits,
    restore_portrait_set,
    restore_portrait_sets,
)
from src.importer.san14_rdb import (
    detect_game_dirs,
    get_importer_status,
    is_san14_running,
    list_portrait_slots,
    render_slot_thumbnail,
    resolve_rdb_dir,
)

__all__ = [
    "decode_bc3",
    "encode_bc3",
    "parse_g1t",
    "replace_g1t_texture",
    "detect_game_dirs",
    "get_importer_status",
    "import_portrait_set",
    "import_portrait_sets",
    "is_san14_running",
    "list_portrait_slots",
    "render_slot_thumbnail",
    "resolve_rdb_dir",
    "restore_all_portraits",
    "restore_portrait_set",
    "restore_portrait_sets",
]
