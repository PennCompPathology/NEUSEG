
import math
import numpy as np

import pdnl_sana as sana
import pdnl_sana.geo

from scipy.interpolate import make_smoothing_spline, CubicSpline

from PySide6.QtGui import QPen, QPainter
from PySide6.QtCore import Qt, QLine, QPoint


class Vertex:
    def __init__(self, pos):
        self.pos = pos
        self.is_hovered = False

    def set_pos(self, pos):
        self.pos = pos

    def draw(self, qp: QPainter, zoom_factor=1.0, radius=1):
        orig_pen = qp.pen()
        if self.is_hovered:
            color = Qt.yellow
        else:
            color = Qt.red

        pen = qp.pen()
        pen.setColor(color)
        qp.setPen(pen)
        qp.drawEllipse(self.pos * zoom_factor, radius, radius)

        qp.setPen(orig_pen)

    def distance_to(self, xy):
        return math.sqrt((self.pos.x() - xy[0])**2 + (self.pos.y() - xy[1])**2)

class GenericAnnotation:
    def __init__(self):
        pass

class ManualSeg(GenericAnnotation):
    def __init__(self):
        super().__init__()

        self.saved = False
        self.is_gm = False
        self.is_wm = False
        self.is_polygon = False
        self.is_seg = True
        self.done = False
        self.roi = None
        self.vertices = []
        self.is_hovered = False
        self.name = ""

        self.csf0 = None
        self.csf1 = None
        self.csf2 = None
        self.wm0 = None
        self.wm1 = None
        self.wm2 = None

    def draw(self, qp, zoom_factor):
        if not self.csf0 is None:
            self.csf0.draw(qp, zoom_factor)
        if not self.csf1 is None:
            self.csf1.draw(qp, zoom_factor)
            if not self.csf2 is None:
                self.csf2.draw(qp, zoom_factor)
                self.draw_bezier(self.csf0.pos, self.csf1.pos, self.csf2.pos, qp, zoom_factor)
        if not self.wm0 is None:
            self.wm0.draw(qp, zoom_factor)
            qp.drawLine(self.csf1.pos*zoom_factor, self.wm0.pos*zoom_factor)
        if not self.wm1 is None:
            self.wm1.draw(qp, zoom_factor)
            qp.drawLine(self.csf0.pos*zoom_factor, self.wm1.pos*zoom_factor)
            if not self.wm2 is None:
                self.wm2.draw(qp, zoom_factor)
                self.draw_bezier(self.wm0.pos, self.wm1.pos, self.wm2.pos, qp, zoom_factor)

    def pos_to_arr(self, pos):
        return np.array([pos.x(), pos.y()])
    
    def calculate_bezier(self, p0, p1, p2, N=21):
        p0, p2, p1 = [self.pos_to_arr(x) for x in [p0, p1, p2]]

        t = np.linspace(0, 1, N)[:, np.newaxis]
        curve = (1-t)**2*p0 + 2*(1-t)*t*p1 + t**2*p2

        x = curve[:,0]
        y = curve[:,1]
        return x, y
    
    def draw_bezier(self, p0, p1, p2, qp, zoom_factor, N=21):
        x, y = self.calculate_bezier(p0, p1, p2, N=N)
        for i in range(len(x)-1):
            qp.drawLine(QLine(QPoint(x[i], y[i])*zoom_factor, QPoint(x[i+1], y[i+1])*zoom_factor))

    def set_vertices(self):
        self.vertices = [self.csf0, self.csf1, self.csf2, self.wm0, self.wm1, self.wm2]        
    def save(self):
        """Freeze the clicked points into the final ROI curves/polygons."""
        self.saved = True

        self.set_vertices()
    
        csf_x, csf_y = self.calculate_bezier(self.csf0.pos, self.csf1.pos, self.csf2.pos)
        csf = sana.geo.Curve(csf_x, csf_y)
        wm_x, wm_y = self.calculate_bezier(self.wm0.pos, self.wm1.pos, self.wm2.pos)
        gm = sana.geo.Curve(wm_x, wm_y)

        # side walls connecting the CSF endpoints to the GM/WM endpoints
        s0 = sana.geo.curve_like(csf, [self.csf1.pos.x(), self.wm0.pos.x()],
                                 [self.csf1.pos.y(), self.wm0.pos.y()]).astype(float)
        s1 = sana.geo.curve_like(csf, [self.csf0.pos.x(), self.wm1.pos.x()],
                                 [self.csf0.pos.y(), self.wm1.pos.y()]).astype(float)

        ctr = sana.geo.point_like(csf, 0, 0)
        curves = [csf, gm, s0, s1]

        # rotate so the CSF boundary lies horizontal
        angle = csf.get_angle()
        [x.rotate(ctr, -angle) for x in curves]

        # make sure CSF is above GM/WM, not below
        if np.mean(csf[:, 1]) > np.mean(gm[:, 1]):
            angle += 180
            [x.rotate(ctr, 180) for x in curves]

        # whichever wall sits further left is the left wall
        if np.mean(s0[:, 0]) < np.mean(s1[:, 0]):
            left, right = s0, s1
        else:
            left, right = s1, s0

        # walk the ROI boundary consistently: CSF left-to-right, down the right
        # wall, GM/WM right-to-left, up the left wall
        if csf[0, 0] > csf[-1, 0]:
            csf = csf[::-1]
        if right[0, 1] > right[-1, 1]:
            right = right[::-1]
        if gm[0, 0] < gm[-1, 0]:
            gm = gm[::-1]
        if left[0, 1] < left[-1, 1]:
            left = left[::-1]

        [x.rotate(ctr, angle) for x in curves]

        self.csf_gm_seg = csf
        self.gm_wm_seg = gm
        self.left_wall = left
        self.right_wall = right
        roi_vertices = np.concatenate([self.csf_gm_seg, self.right_wall, self.gm_wm_seg, self.left_wall], axis=0)
        self.roi = sana.geo.polygon_like(csf, *roi_vertices.T)

class Polygon(GenericAnnotation):
    def __init__(self):
        super().__init__()
        self.saved = False
        self.is_gm = False
        self.is_wm = False
        self.is_polygon = True
        self.is_seg = False
        self.done = False
        self.roi = None
        self.vertices = []
        self.is_hovered = False
        self.name = ""

    def add_vertex(self, pos):
        vertex = Vertex(pos)
        self.vertices.append(vertex)

    def draw(self, qp, zoom_factor):
        for v in self.vertices:
            v.draw(qp, zoom_factor)
        for i in range(len(self.vertices)-1):
            v0 = self.vertices[i]
            v1 = self.vertices[i+1]
            qp.drawLine(QLine(v0.pos * zoom_factor, v1.pos * zoom_factor))
        if self.saved:
            qp.drawLine(QLine(self.vertices[-1].pos * zoom_factor, self.vertices[0].pos * zoom_factor))

    def save(self):
        """Freeze the clicked points into the final ROI curves/polygons."""
        self.saved = True

        self.roi = sana.geo.Polygon(
            [v.pos.x() for v in self.vertices], 
            [v.pos.y() for v in self.vertices]
        ).astype(float).connect()

class Annotation:
    def __init__(self, is_gm, is_wm):
        # CSF/GM boundary endpoints, and the contour they were sampled from
        self.csf0 = None
        self.csf1 = None
        self.csf_poly = None
        self.csf0_idx = None
        self.csf1_idx = None

        # GM/WM boundary endpoints, and the contour they were sampled from
        self.wm0 = None
        self.wm1 = None
        self.wm_poly = None
        self.wm0_idx = None
        self.wm1_idx = None

        # the two extra corners that close off a WM box
        self.wm2 = None
        self.wm3 = None

        self.is_gm = is_gm
        self.is_wm = is_wm
        self.is_seg = False
        self.is_polygon = False
        self.is_hovered = False
        self.saved = False
        self.done = False
        self.name = ""

    def save(self):
        """Freeze the clicked points into the final ROI curves/polygons."""
        self.saved = True

        if self.is_gm:
            self._build_gm_roi()
            if self.is_polygon:
                self._build_polygon()
        else:
            # deep WM: a plain quadrilateral through the four clicked corners
            self.wm_roi = sana.geo.Polygon(
                [self.wm0.x(), self.wm1.x(), self.wm2.x(), self.wm3.x()],
                [self.wm0.y(), self.wm1.y(), self.wm2.y(), self.wm3.y()],
            ).astype(float).connect()

    def _boundary_curve(self, poly, i0, i1, p0, p1):
        """Smooth the contour arc between two vertices.

        Falls back to the straight chord when there is no contour to follow, or
        when the polynomial fit fails (near-vertical or degenerate arcs).
        """
        if poly is None:
            return sana.geo.Curve([p0.x(), p1.x()], [p0.y(), p1.y()]).astype(float)

        arc = poly.slice_shortest(i0, i1).astype(float)
        smoothed = sana.interpolate.fit_rotated_polynomial(arc, 3, 20)
        if smoothed is None:
            return poly[np.array([i0, i1])].to_curve()
        return smoothed

    def _build_gm_roi(self):
        """Orient the four GM boundary curves into a consistent winding.

        Downstream sampling assumes CSF runs left-to-right along the top, GM/WM
        right-to-left along the bottom, and the walls run between them. The
        curves are rotated flat, flipped into that order, then rotated back.
        """
        csf = self._boundary_curve(self.csf_poly, self.csf0_idx, self.csf1_idx,
                                   self.csf0, self.csf1)
        gm = self._boundary_curve(self.wm_poly, self.wm0_idx, self.wm1_idx,
                                  self.wm0, self.wm1)

        # side walls connecting the CSF endpoints to the GM/WM endpoints
        s0 = sana.geo.curve_like(csf, [self.csf0.x(), self.wm0.x()],
                                 [self.csf0.y(), self.wm0.y()]).astype(float)
        s1 = sana.geo.curve_like(csf, [self.csf1.x(), self.wm1.x()],
                                 [self.csf1.y(), self.wm1.y()]).astype(float)

        ctr = sana.geo.point_like(csf, 0, 0)
        curves = [csf, gm, s0, s1]

        # rotate so the CSF boundary lies horizontal
        angle = csf.get_angle()
        [x.rotate(ctr, -angle) for x in curves]

        # make sure CSF is above GM/WM, not below
        if np.mean(csf[:, 1]) > np.mean(gm[:, 1]):
            angle += 180
            [x.rotate(ctr, 180) for x in curves]

        # whichever wall sits further left is the left wall
        if np.mean(s0[:, 0]) < np.mean(s1[:, 0]):
            left, right = s0, s1
        else:
            left, right = s1, s0

        # walk the ROI boundary consistently: CSF left-to-right, down the right
        # wall, GM/WM right-to-left, up the left wall
        if csf[0, 0] > csf[-1, 0]:
            csf = csf[::-1]
        if right[0, 1] > right[-1, 1]:
            right = right[::-1]
        if gm[0, 0] < gm[-1, 0]:
            gm = gm[::-1]
        if left[0, 1] < left[-1, 1]:
            left = left[::-1]

        [x.rotate(ctr, angle) for x in curves]

        self.csf_gm_seg = csf
        self.gm_wm_seg = gm
        self.left_wall = left
        self.right_wall = right
        roi_vertices = np.concatenate([self.csf_gm_seg, self.right_wall, self.gm_wm_seg, self.left_wall], axis=0)
        self.roi = sana.geo.polygon_like(csf, *roi_vertices.T)

    def _build_polygon(self):
        """Close the GM/WM boundary into a WM polygon with the two extra corners.

        The corners can be given in either order, so both windings are built and
        the one enclosing more area wins (the other self-intersects).
        """
        candidates = [
            sana.geo.Polygon(
                [*self.gm_wm_seg[:, 0], a.x(), b.x()],
                [*self.gm_wm_seg[:, 1], a.y(), b.y()],
            ).astype(float)
            for a, b in ((self.wm2, self.wm3), (self.wm3, self.wm2))
        ]
        first, second = candidates
        winner = first if first.get_area() > second.get_area() else second
        self.wm_roi = winner.connect()

