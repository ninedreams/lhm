#!/usr/bin/env python3
"""校验 PR 描述按 .github/PULL_REQUEST_TEMPLATE.md 完成勾选。

从环境变量 PR_BODY 读取 PR 描述，要求：
  1. 「修改模块」与「已完成的编译 / 测试」两节各至少勾选一项；
  2. 勾选了 Others 时，同行冒号后或其后紧跟的非空文本必须给出说明。
任何一项不满足即以非 0 退出，并打印可定位的原因。
"""

import os
import re
import sys

SECTIONS = [
    ("修改模块", "修改模块"),
    ("编译 / 测试", "编译/测试"),
]

HEADER_RE = re.compile(r"^\s{0,3}(#{1,6})\s*(.*?)\s*$")
CHECKED_RE = re.compile(r"^\s*[-*+]\s*\[[xX]\]\s*(.*)$")
CHECKBOX_RE = re.compile(r"^\s*[-*+]\s*\[[ xX]\]\s*(.*)$")
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)


def split_sections(body):
    """把 PR 描述按 markdown 标题切分为 {标题文本: 该节正文}。"""
    sections = {}
    cur_title, cur_lines = None, []
    for line in body.splitlines():
        m = HEADER_RE.match(line)
        if m:
            if cur_title is not None:
                sections[cur_title] = "\n".join(cur_lines)
            cur_title, cur_lines = m.group(2), []
        elif cur_title is not None:
            cur_lines.append(line)
    if cur_title is not None:
        sections[cur_title] = "\n".join(cur_lines)
    return sections


def find_section(sections, keyword):
    for title, text in sections.items():
        if keyword in title:
            return text
    return None


def check_section(text, label):
    """返回该节的问题列表；空列表表示通过。"""
    if text is None:
        return ["缺少「%s」小节" % label]
    cleaned = COMMENT_RE.sub("", text)
    lines = cleaned.splitlines()
    checked = []
    for idx, line in enumerate(lines):
        m = CHECKED_RE.match(line)
        if not m:
            continue
        body = m.group(1).strip()
        checked.append((idx, body))
    if not checked:
        return ["「%s」未勾选任何一项" % label]

    errs = []
    for idx, body in checked:
        if not re.match(r"others\s*[:：]", body, re.I):
            continue
        rest = re.split(r"others\s*[:：]", body, 1, flags=re.I)[1].strip()
        if rest:
            continue
        # 冒号后为空：允许在后续（非空、非复选框）行里写说明
        note = ""
        for nxt in lines[idx + 1:]:
            s = nxt.strip()
            if not s:
                continue
            if CHECKBOX_RE.match(nxt):
                break
            note = s
            break
        if not note:
            errs.append("「%s」勾选了 Others 但未填写说明" % label)
    return errs


def main():
    body = os.environ.get("PR_BODY") or ""
    if not body.strip():
        print("PR 描述为空：请按模板填写「修改模块」与「已完成的编译 / 测试」勾选")
        return 1
    sections = split_sections(body)
    errs = []
    for keyword, label in SECTIONS:
        text = find_section(sections, keyword)
        errs.extend(check_section(text, label))
    if errs:
        print("PR 勾选校验失败：")
        for e in errs:
            print("  - " + e)
        return 1
    print("PR 勾选校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
