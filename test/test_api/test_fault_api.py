import numpy as np
import pytest

import gempy as gp
from gempy.core.data.structural_group import FaultsRelationSpecialCase
from gempy.core.data.validation import ModelValidationError


def test_fault_api():
    frame = _create_structural_frame()
    gp.set_is_fault(
        frame=frame,
        fault_groups=['1', '3'],
        faults_relation_type=FaultsRelationSpecialCase.OFFSET_FORMATIONS,
    )

    print(frame)

    print(frame.fault_relations)
    np.testing.assert_array_equal(
        frame.fault_relations,
        np.array(
            [
                [False, True, False, True],
                [False, False, False, False],
                [False, False, False, True],
                [False, False, False, False]
            ]
        )
    )


def test_fault_api_setter():
    frame = _create_structural_frame()

    # Use the setter to set the fault_relations
    frame.fault_relations = np.array(
        [
            [False, True, False, True],
            [False, False, False, False],
            [False, False, False, True],
            [False, False, False, False]
        ]
    )

    # Now we verify if the StructuralGroup fault_relations have been updated correctly

    assert frame.structural_groups[0].fault_relations == [frame.structural_groups[1], frame.structural_groups[3]]
    assert frame.structural_groups[1].fault_relations == FaultsRelationSpecialCase.OFFSET_NONE
    assert frame.structural_groups[2].fault_relations == FaultsRelationSpecialCase.OFFSET_ALL
    # ! Last group does not matter really. assert frame.structural_groups[3].fault_relations == FaultsRelationSpecialCase.OFFSET_NONE


@pytest.mark.parametrize("row_of_fault_3, offset_group", [
    ([True, False, False, True], "1"),  # every group below is offset too
    ([False, True, False, False], "2"),  # no group below is offset
    ([False, False, True, True], "3"),  # the fault itself
])
def test_fault_relation_that_cannot_be_applied_raises(row_of_fault_3, offset_group):
    frame = _create_structural_frame()
    gp.set_is_fault(frame, ["1", "3"])
    before = frame.fault_relations

    matrix = np.zeros((4, 4), dtype=bool)
    matrix[0, 1] = True
    matrix[2] = row_of_fault_3
    with pytest.raises(ModelValidationError) as error:
        gp.set_fault_relation(frame, matrix)

    assert error.value.reason == "fault_offsets_older_group"
    assert error.value.context == {"fault_name": "3", "group_name": offset_group}
    np.testing.assert_array_equal(frame.fault_relations, before)  # nothing was changed


def test_fault_relation_set_before_the_group_is_a_fault_is_not_dropped():
    frame = _create_structural_frame()
    matrix = np.zeros((4, 4), dtype=int)
    matrix[2] = [1, 0, 0, 1]
    frame.fault_relations = matrix
    assert not frame.fault_relations.any()  # no faults yet, so nothing is offset

    frame.structural_groups[2].structural_relation = gp.data.StackRelationType.FAULT
    with pytest.raises(ModelValidationError, match="Fault 3 cannot affect older fault 1"):
        _ = frame.fault_relations


def _create_structural_frame():
    frame = gp.data.StructuralFrame(
        structural_groups=[
            gp.data.StructuralGroup(
                name='1',
                elements=[],
                structural_relation=gp.data.StackRelationType.ERODE
            ),
            gp.data.StructuralGroup(
                name='2',
                elements=[],
                structural_relation=gp.data.StackRelationType.ERODE
            ),
            gp.data.StructuralGroup(
                name='3',
                elements=[],
                structural_relation=gp.data.StackRelationType.ERODE
            ),
            gp.data.StructuralGroup(
                name='4',
                elements=[],
                structural_relation=gp.data.StackRelationType.ERODE
            ),
        ],
        color_gen=gp.ColorsGenerator()  # * Irrlevant for this test
    )
    return frame
