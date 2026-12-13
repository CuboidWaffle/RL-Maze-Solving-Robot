# this script is to fix the absent collision data when urdf files are exported from onshape by copying the display data and using it as the collision hitbox

print("adding col")

import xml.etree.ElementTree as et
import copy

input_urdf = "robot.urdf"
output_urdf = "robot.urdf"

tree = et.parse(input_urdf)
root = tree.getroot()

for link in root.findall("link"):

    if link.find("collision") is not None:
        continue

    for visual in link.findall("visual"):
        collision = et.Element("collision")

        for tag in ("origin", "geometry"):
            element = visual.find(tag)
            if element is not None:
                collision.append(copy.deepcopy(element))

        link.append(collision)

tree.write(output_urdf, encoding="utf-8", xml_declaration=True)
