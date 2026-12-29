#!/usr/bin/env python
"""
Handles the list of positions, including manipulation and 
display in graphics scene.

This is displayed in the mosaic tab, but is technically an 
independent SteveModule() like object.

Hazen 10/18
Jeff 3/22
"""

import math
from PyQt5 import QtCore, QtGui, QtWidgets

import storm_control.steve.comm as comm
import storm_control.steve.coord as coord
import storm_control.steve.steveItems as steveItems


class PositionItem(steveItems.SteveItem):
    """
    These are the square boxes that are used for displaying
    positions of interest
    """
    brush = QtGui.QBrush(QtGui.QColor(255,255,255,0))
    data_type = "position"
    deselected_pen = QtGui.QPen(QtGui.QColor(0,0,255))
    rectangle_size = 1
    selected_pen = QtGui.QPen(QtGui.QColor(255,0,0))

    def __init__(self, a_point = None, z_um = None, focus_offset = None, **kwds):
        super().__init__(**kwds)

        self.a_point = None
        self.z_um = None if z_um is None else float(z_um)
        # NaN (or None) means no Z: the stage Z is left unchanged.
        if self.z_um is not None and math.isnan(self.z_um):
            self.z_um = None
        if self.z_um is not None and not math.isfinite(self.z_um):
            raise ValueError("Position Z must be finite or nan")
        # Focus lock (IR / QPD) offset in microns when the position was recorded.
        self.focus_offset = None if focus_offset is None else float(focus_offset)
        if self.focus_offset is not None and not math.isfinite(self.focus_offset):
            raise ValueError("Position focus offset must be finite")
        self.text = None
        self.x_size = coord.umToPix(self.rectangle_size)
        self.y_size = coord.umToPix(self.rectangle_size)
        
        self.graphics_item = QtWidgets.QGraphicsRectItem(0, 0, self.x_size, self.y_size)
        self.graphics_item.setPen(self.deselected_pen)
        self.graphics_item.setBrush(self.brush)
        self.graphics_item.setZValue(1000.0)
        self.setLocation(a_point)

    def getGraphicsItem(self):
        return self.graphics_item

    def getText(self):
        """
        The current position of the object in microns as a text string.
        """
        return self.text

    def movePosition(self, dx_um, dy_um):
        a_point = coord.Point(self.a_point.x_um + dx_um,
                              self.a_point.y_um + dy_um,
                              "um")
        self.setLocation(a_point)

    def getFileText(self):
        # Keep the fourth offset decimal on re-export, even though the
        # positions list displays only three decimals.
        if self.focus_offset is not None:
            offset = "{:.4f}".format(self.focus_offset)
            if not offset.endswith("0"):
                return self.text.rsplit(",", 1)[0] + "," + offset
        return self.text

    def saveItem(self, directory, name_no_extension):
        return self.getFileText()
        
    def setLocation(self, a_point):
        self.a_point = a_point
        self.text = "{0:.2f},{1:.2f}".format(a_point.x_um, a_point.y_um)
        if self.z_um is not None or self.focus_offset is not None:
            # The offset is always the 4th column, so keep a Z column
            # (nan = leave Z unchanged) in front of it.
            self.text += ",nan" if self.z_um is None else ",{0:.2f}".format(self.z_um)
        if self.focus_offset is not None:
            # Microns with nm resolution, matching the focus lock target.
            self.text += ",{0:.3f}".format(self.focus_offset)
        self.graphics_item.setPos(a_point.x_pix - 0.5 * self.x_size,
                                  a_point.y_pix - 0.5 * self.y_size)

    def setSelected(self, selected):
        """
        If the object is selected, increase it's z value and change the pen
        color, otherwise set the object's z value and pen color back to the
        unselected values.
        """
        if selected:
            self.graphics_item.setZValue(2000.0)
            self.graphics_item.setPen(self.selected_pen)
        else:
            self.graphics_item.setZValue(1000.0)
            self.graphics_item.setPen(self.deselected_pen)


class PositionItemLoader(steveItems.SteveItemLoader):
    """
    Creates a PositionItem from saved data.
    """
    def load(self, directory, x, y, z = None, focus_offset = None):
        if focus_offset is not None and not math.isfinite(float(focus_offset)):
            focus_offset = None
        return PositionItem(coord.Point(float(x), float(y), "um"), z_um=z,
                            focus_offset=focus_offset)


class Positions(QtWidgets.QListView):
    """
    The position list view, this is what the user actually interacts with.

    This duck types a steveModule.SteveModule() object.
    """
    def __init__(self, item_store = None, parameters = None, comm_object = None, **kwds):
        super().__init__(**kwds)

        self.comm = comm_object
        self.item_store = item_store
        self.mosaic_event_coord = None
        self.step_size = parameters.get("step_size")
        self.title_bar = None

        PositionItem.deselected_pen.setWidth(parameters.get("pen_width"))
        PositionItem.selected_pen.setWidth(parameters.get("pen_width"))
        PositionItem.rectangle_size = parameters.get("rectangle_size")
                
        # Define the selection state
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)

        self.position_list_model = QtGui.QStandardItemModel()
        self.setModel(self.position_list_model)

        self.setToolTip("Use '4','8','2','6' to move selected position, 'delete' to delete.")

        # Set mosaic file loader. This handles loading PositionItems from a mosaic file.
        self.item_store.addLoader(PositionItem.data_type, PositionItemLoader())

    def addPosition(self, pos, z_um = None, focus_offset = None):
        self.addPositions(((pos, z_um, focus_offset),))

    def addPositions(self, positions):
        """
        Append (coord.Point, optional Z[, optional focus offset]) tuples
        in route order as a batch.
        """
        position_items = [PositionItem(pos[0], z_um=pos[1],
                                       focus_offset=pos[2] if len(pos) > 2 else None)
                          for pos in positions]
        if not position_items:
            return
        standard_items = [PositionsStandardItem(position_item=item)
                          for item in position_items]
        self.item_store.addItems(position_items)
        # One rowsInserted notification rather than one per acquired FOV.
        self.position_list_model.invisibleRootItem().appendRows(standard_items)

        self.updateTitle()

    def handleDeletePositions(self):
        # Loop over all selected indexes and create a list of current items
        selected_indexes = reversed(sorted(self.selectedIndexes())) # Note that the order is important
        current_items = []
        valid_indexes = []
        for index in selected_indexes:
            current_item = self.position_list_model.itemFromIndex(index)
            if isinstance(current_item, PositionsStandardItem):
                current_items.append(current_item)
                valid_indexes.append(index)
        
        for ind in range(len(valid_indexes)):
            self.position_list_model.removeRow(valid_indexes[ind].row())
            self.item_store.removeItem(current_items[ind].position_item.getItemID())
        self.updateTitle()

    def toggleSelectionForSelectedGraphicsItems(self, selected_graphics_items):

        # Compile list of all graphics items
        graphics_item_list = []
        for graphics_item in selected_graphics_items:
            if isinstance(graphics_item, QtWidgets.QGraphicsRectItem):
                graphics_item_list.append(graphics_item)
        
        # Now iterate over all positions
        selected_items = QtCore.QItemSelection()
        deselected_items = QtCore.QItemSelection()
        for index in range(self.position_list_model.rowCount()):
            local_position_item = self.position_list_model.item(index).getPositionItem()
            if local_position_item.getGraphicsItem() in graphics_item_list:
                selected_items.merge(QtCore.QItemSelection(self.position_list_model.indexFromItem(self.position_list_model.item(index)),
                                    self.position_list_model.indexFromItem(self.position_list_model.item(index))),
                                    QtCore.QItemSelectionModel.Select)
                #local_position_item.setSelected(True)
                #self.setSelected(index)
            else:
                deselected_items.merge(QtCore.QItemSelection(self.position_list_model.indexFromItem(self.position_list_model.item(index)),
                                    self.position_list_model.indexFromItem(self.position_list_model.item(index))),
                                    QtCore.QItemSelectionModel.Select)
                #local_position_item.setSelected(False)
        
        # Update the selection
        self.clearSelection()
        self.selectionModel().select(selected_items, QtCore.QItemSelectionModel.Select)

    def selectionChanged(self, selected, deselected):
        """
        Called when the selected items in the list change.
        """
        # First deactivate the deselected
        for index in deselected.indexes():
            previous_item = self.position_list_model.itemFromIndex(index)
            if isinstance(previous_item, PositionsStandardItem):
                previous_item.setSelected(False)

        # Then activate the selected
        for index in selected.indexes():
            current_item = self.position_list_model.itemFromIndex(index)
            if isinstance(current_item, PositionsStandardItem):
                current_item.setSelected(True)
        
        # Update the viewport
        self.viewport().update()

    def currentTabChanged(self, tab_index):

        # Clear the model and re-create from the items as other
        # modules (in other tabs) can also add positions.
        if (tab_index == 0):
            self.position_list_model.clear()
            for elt in self.item_store.itemIterator(item_type = PositionItem):
                positions_standard_item = PositionsStandardItem(position_item = elt)
                self.position_list_model.appendRow(positions_standard_item)

            self.updateTitle()

    def handleRecordPosition(self, ignored):
        self.addPosition(self.mosaic_event_coord)

    def handleRecordCurrentPosition(self, ignored = None):
        if self.comm is None:
            self.handleCurrentPositionError("HAL communication is not configured.")
            return
        if self.comm.isBusy():
            self.handleCurrentPositionError("Steve is communicating with HAL. Try again when it finishes.")
            return
        request = comm.CommMessagePosition(include_z=True,
                                          include_focus_offset=True,
                                          finalizer_fn=self.handleCurrentPosition,
                                          error_fn=self.handleCurrentPositionError)
        if self.comm.sendMessage(request) is False:
            self.handleCurrentPositionError("Cannot connect to HAL. Start HAL and try again.")

    def handleCurrentPosition(self, request, response):
        try:
            xyz = [float(response.getResponse("stage_" + axis)) for axis in "xyz"]
            if not all(math.isfinite(value) for value in xyz):
                raise ValueError("Nonfinite stage position")
        except (TypeError, ValueError):
            self.handleCurrentPositionError(
                "HAL did not return valid X, Y and motorized Z positions. "
                "Install the HAL part of the Record current position update.")
            return
        try:
            focus_offset = float(response.getResponse("focus_offset"))
            if not math.isfinite(focus_offset):
                raise ValueError("Nonfinite focus offset")
        except (TypeError, ValueError):
            self.handleCurrentPositionError(
                "HAL did not return a valid focus lock offset. "
                "Install the HAL part of the focus offset update and check that "
                "the focus lock is running with a good IR signal.")
            return
        self.addPosition(coord.Point(xyz[0], xyz[1], "um"), z_um=xyz[2],
                         focus_offset=focus_offset)

    def handleCurrentPositionError(self, message):
        QtWidgets.QMessageBox.warning(self, "Record current position", str(message))
            
    def keyPressEvent(self, event):
        # Loop over all selected indexes and create a list of current items
        selected_indexes = reversed(sorted(self.selectedIndexes())) # Note that the order is important
        current_items = []
        valid_indexes = []
        for index in selected_indexes:
            current_item = self.position_list_model.itemFromIndex(index)
            if isinstance(current_item, PositionsStandardItem):
                current_items.append(current_item)
                valid_indexes.append(index)
        
        # Determine the action and apply
        which_key = event.key()
        # Delete current item.
        if (which_key == QtCore.Qt.Key_Backspace) or (which_key == QtCore.Qt.Key_Delete):
            for ind in range(len(valid_indexes)):
                self.position_list_model.removeRow(valid_indexes[ind].row())
                self.item_store.removeItem(current_items[ind].position_item.getItemID())
            self.updateTitle()

        elif which_key in [QtCore.Qt.Key_8, QtCore.Qt.Key_2, QtCore.Qt.Key_4, QtCore.Qt.Key_6]:
            if event.modifiers() & QtCore.Qt.ControlModifier:
                scale_modifier = 10
            else:
                scale_modifier = 1
            for current_item in current_items:
                if (which_key == QtCore.Qt.Key_8):
                    current_item.movePosition(0.0, -self.step_size*scale_modifier)
                elif (which_key == QtCore.Qt.Key_2):
                    current_item.movePosition(0.0, self.step_size*scale_modifier)
                elif (which_key == QtCore.Qt.Key_4):
                    current_item.movePosition(-self.step_size*scale_modifier, 0.0)
                elif (which_key == QtCore.Qt.Key_6):
                    current_item.movePosition(self.step_size*scale_modifier, 0.0)
        else:
            super().keyPressEvent(event)

    def loadPositions(self, filename):
        new_positions = []
        with open(filename) as fp:
            for line in fp:
                try:
                    values = [float(value) for value in line.strip().split(",")]
                    if len(values) not in (2, 3, 4) or not all(math.isfinite(value) for value in values[:2]):
                        continue
                    # A nan Z means leave Z unchanged.
                    z_um = values[2] if len(values) >= 3 and math.isfinite(values[2]) else None
                    if len(values) >= 3 and math.isinf(values[2]):
                        continue
                    # A 'nan' offset marks a row that was saved without one.
                    focus_offset = values[3] if len(values) == 4 and math.isfinite(values[3]) else None
                    new_positions.append((coord.Point(values[0], values[1], "um"), z_um, focus_offset))
                except ValueError:
                    pass
        self.addPositions(new_positions)

    def mosaicLoaded(self):
        # Clear the current positions model. We need to do this otherwise
        # we'll get duplicates of whatever is currently in the model.
        self.position_list_model.clear()        
        for position_item in self.item_store.itemIterator(item_type = PositionItem):
            positions_standard_item = PositionsStandardItem(position_item = position_item)
            self.position_list_model.appendRow(positions_standard_item)

    def savePositions(self, filename):
        items = list(self.item_store.itemIterator(item_type = PositionItem))
        include_offset = any(item.focus_offset is not None for item in items)
        include_z = include_offset or any(item.z_um is not None for item in items)
        with open(filename, "w") as fp:
            for item in items:
                text = item.getFileText()
                # Keep a rectangular file if old cursor positions are mixed
                # with current-stage recordings. A nan Z leaves Z unchanged
                # when this row is later used by Dave; a nan offset marks a
                # missing focus offset (columns are x,y,z,focus_offset).
                if include_z and item.z_um is None and item.focus_offset is None:
                    text += ",nan"
                if include_offset and item.focus_offset is None:
                    text += ",nan"
                fp.write(text + '\n')

    def setMosaicEventCoord(self, a_coord):
        self.mosaic_event_coord = a_coord
        
    def setTitleBar(self, title_bar):
        self.title_bar = title_bar
        
#    def setSceneItemsVisible(self, visible):
#        ScenePositionItem.visible = visible

    def updateTitle(self):
        if self.title_bar is not None:
            n = self.position_list_model.rowCount()
            if (n == 0):
                self.title_bar.setTitle("Positions")
            else:
                self.title_bar.setTitle("Positions ({0:d} total)".format(n))


class PositionsStandardItem(QtGui.QStandardItem):

    def __init__(self, position_item = None, **kwds):
        super().__init__(**kwds)
        self.position_item = position_item
        self.setText(self.position_item.getText())

    def getPositionItem(self):
        return self.position_item

    def movePosition(self, dx_um, dy_um):
        self.position_item.movePosition(dx_um, dy_um)
        self.setText(self.position_item.getText())

    def setSelected(self, selected):
        self.position_item.setSelected(selected)


#
# The MIT License
#
# Copyright (c) 2018 Zhuang Lab, Harvard University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
