


def xyz(vector):
    return [vector.x_val, vector.y_val, vector.z_val]

def pose(position, orientation):
    return {"xyz_m": xyz(position), "quat_xyzw": [*xyz(orientation), orientation.w_val]}
