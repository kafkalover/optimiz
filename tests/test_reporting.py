"""Тесты печати сравнительных таблиц."""

from optimiz.reporting import print_table


def test_print_table_alignment(capsys):
    print_table(["Метод", "Loss"], [["AdamW", "1e-3"], ["SOAP", "2e-5"]])
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    # заголовок + разделитель + 2 строки данных
    assert len(lines) == 4
    assert lines[0].startswith("Метод")
    assert "AdamW" in lines[2]
    assert "SOAP" in lines[3]


def test_print_table_empty_rows(capsys):
    print_table(["a"], [])
    out = capsys.readouterr().out
    assert out.strip().splitlines()[0] == "a"