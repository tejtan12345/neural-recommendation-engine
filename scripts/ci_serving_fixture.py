import numpy as np
import onnx
from onnx import helper, TensorProto
from pathlib import Path
p = Path("ci-fixture")
p.mkdir(exist_ok=True)
x = helper.make_tensor_value_info("history", TensorProto.INT64, [1,20])
y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1,4])
t = helper.make_tensor("logits", TensorProto.FLOAT,[1,4],[0,9,8,7])
graph = helper.make_graph([helper.make_node("Constant", [], ["scores"], value=t)],"fixture",[x],[y])
model = helper.make_model(graph,opset_imports=[helper.make_opsetid("",17)],ir_version=10)
onnx.checker.check_model(model)
onnx.save(model,p/"sasrec.onnx")
np.savez(p/"catalog.npz",seen=[False,True,True,True],pop=[0,10,3,1],titles=["","Alpha","Beta","Gamma"])
