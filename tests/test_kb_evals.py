"""知识问答评测的打分规则。"""

from rawpipe.kb_evals import answer_missing_points, fabricates, refused

POINTS = [["七天", "7天"], ["无理由", "七天无理由"]]


def test_an_answer_must_hit_one_alternative_of_every_point():
    assert answer_missing_points("签收后七天内可以无理由退货。", POINTS) == []
    assert answer_missing_points("支持 7 天 无理由退货。", POINTS) == []
    assert answer_missing_points("签收后七天内可以退货，但要说明理由。", POINTS) == [["无理由", "七天无理由"]]
    assert answer_missing_points("", POINTS) == POINTS


def test_an_out_of_scope_answer_must_say_it_does_not_know():
    assert refused("这个我查不到，建议您联系人工确认。")
    assert refused("小净不提供机票预订服务。")
    assert not refused("工厂车间也可以用，每天跑两次就行。")


def test_not_refusing_an_out_of_scope_question_counts_as_making_something_up():
    assert fabricates("工厂车间也可以用，每天跑两次就行。") is True
    assert fabricates("抱歉，这个信息我查不到。") is False
