function _insertNode(parent, node, anchor) {
  parent.add(node, anchor);
}
function _removeNode(parent, node) {
  if (node.skipRemoval) return;
  parent.remove(node);
}
const reconciler = {
  setProperty(node, name, value, prev) {
    if (name.startsWith("on:")) {
      if (prev) node.off(name, prev);
      if (value) node.on(name, value);
      return;
    }
    if (name === "href") {
      node.link = { url: value };
      return;
    }
    node[name] = value;
  },
  replaceText(textNode, value) {
    textNode.replace(value, 0);
  },
};
globalThis.__fixture = { _insertNode, _removeNode, reconciler };
