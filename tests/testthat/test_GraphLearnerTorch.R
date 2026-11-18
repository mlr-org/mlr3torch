# `as_learner_torch()` runs the graph as it is, so the graph has to configure the whole training:
# the model operator, which holds its parameters, and the loss and the optimizer
torch_learner = function(graph, task_type = "classif", id = NULL, ...) {
  has = function(class) some(graph$pipeops, function(po) test_class(po, class))
  if (!has("PipeOpTorchLoss")) {
    graph = graph %>>% po("torch_loss", if (task_type == "classif") "cross_entropy" else "mse")
  }
  if (!has("PipeOpTorchOptimizer")) {
    graph = graph %>>% po("torch_optimizer", "adam")
  }
  as_learner_torch(graph %>>% po(paste0("torch_model_", task_type), ...), id = id)
}

simple_graph = function() {
  po("torch_ingress_num") %>>%
    nn("linear", out_features = 5) %>>%
    nn("relu") %>>%
    nn("head") %>>%
    po("torch_loss", "cross_entropy") %>>%
    po("torch_optimizer", "adam", lr = 0.1)
}

test_that("classification: train and predict", {
  task = tsk("iris")
  learner = torch_learner(simple_graph(), epochs = 1, batch_size = 32)

  expect_class(learner, "GraphLearner")
  expect_equal(learner$id, "classif.graph")
  expect_equal(learner$task_type, "classif")

  learner$train(task)
  expect_class(learner$network, c("nn_graph", "nn_module"))
  expect_class(learner$base_learner(), "LearnerTorchModel")

  pred = learner$predict(task)
  expect_class(pred, "PredictionClassif")
  expect_equal(pred$row_ids, task$row_ids)
})
test_that("the network and the dataset match the ingress of the graph", {
  task = tsk("iris")
  learner = torch_learner(simple_graph(), epochs = 1, batch_size = 32)
  learner$train(task)

  expect_equal(names(learner$network$shapes_in), "torch_ingress_num.input")
  ds = learner$dataset(task)
  batch = ds$.getbatch(1:2)
  expect_equal(names(batch$x), "torch_ingress_num.input")
  out = with_no_grad(invoke(learner$network, .args = batch$x))
  expect_equal(out$shape, c(2, 3))
})

test_that("hyperparameters of the graph are exposed and used", {
  learner = torch_learner(simple_graph(), epochs = 1, batch_size = 32)

  expect_subset(c("linear.out_features", "linear.bias", "head.bias"), learner$param_set$ids())
  expect_equal(learner$param_set$values$linear.out_features, 5)
  # the parameters of the model operator keep its id as prefix
  expect_equal(learner$param_set$values$torch_model_classif.epochs, 1)
  expect_equal(learner$param_set$values$torch_optimizer.lr, 0.1)

  learner$param_set$set_values(linear.out_features = 7)
  learner$train(tsk("iris"))
  expect_equal(learner$network$graph$pipeops$linear$module$out_features, 7)
})

test_that("loss, optimizer and callbacks are read from the graph", {
  graph = simple_graph() %>>% po("torch_callbacks", t_clbk("checkpoint", freq = 2))
  learner = torch_learner(graph, epochs = 1, batch_size = 32)

  expect_equal(learner$loss$id, "cross_entropy")
  expect_equal(learner$optimizer$id, "adam")
  expect_equal(ids(learner$callbacks), "checkpoint")
  expect_equal(learner$param_set$values$torch_callbacks.checkpoint.freq, 2)
})

test_that("the graph configures the training, the id is taken from the argument", {
  path = tempfile()
  graph = po("torch_ingress_num") %>>% nn("head") %>>%
    po("torch_loss", t_loss("cross_entropy", reduction = "sum")) %>>%
    po("torch_optimizer", t_opt("sgd", lr = 0.5)) %>>%
    po("torch_callbacks", t_clbk("checkpoint", freq = 1, path = path))
  learner = torch_learner(graph, id = "my_learner", epochs = 1, batch_size = 32)

  expect_equal(learner$id, "my_learner")
  expect_equal(learner$optimizer$id, "sgd")
  expect_equal(learner$param_set$values$torch_optimizer.lr, 0.5)
  expect_equal(learner$param_set$values$torch_loss.reduction, "sum")
  expect_equal(ids(learner$callbacks), "checkpoint")
  expect_equal(learner$param_set$values$torch_callbacks.checkpoint.freq, 1)

  learner$train(tsk("iris"))
  expect_equal(learner$base_learner()$model$callbacks$checkpoint$path, path)
})

test_that("loss, optimizer and callbacks are read-only, the graph configures them", {
  learner = torch_learner(simple_graph() %>>% po("torch_callbacks", t_clbk("history")),
    epochs = 1, batch_size = 32)

  expect_error({learner$loss = t_loss("cross_entropy")}, "read-only")
  expect_error({learner$optimizer = t_opt("sgd")}, "read-only")
  expect_error({learner$callbacks = t_clbk("history")}, "read-only")

  # they are configured through the operators of the graph and their parameters
  learner$param_set$set_values(torch_loss.reduction = "sum", torch_optimizer.lr = 0.5)
  expect_equal(learner$loss$id, "cross_entropy")
  expect_equal(learner$optimizer$id, "adam")
  expect_equal(ids(learner$callbacks), "history")

  learner$train(tsk("iris"))
  expect_data_table(learner$base_learner()$model$callbacks$history)
})

test_that("PipeOp and GraphLearner methods", {
  learner = torch_learner(po("torch_ingress_num") %>>% nn("head"), task_type = "regr",
    epochs = 1, batch_size = 16)
  expect_class(learner, "GraphLearner")
  learner$train(tsk("mtcars"))
  expect_class(learner$network, "nn_graph")

  glrn = as_learner(simple_graph() %>>% po("torch_model_classif", epochs = 1, batch_size = 32))
  learner2 = as_learner_torch(glrn)
  expect_class(learner2, "GraphLearner")
  expect_equal(learner2$task_type, "classif")
  expect_equal(learner2$id, glrn$id)
  expect_equal(learner2$param_set$values$torch_model_classif.epochs, 1)
})

two_ingress_graph = function() {
  gunion(list(
    po("select", id = "select_sepal", selector = selector_grep("^Sepal")) %>>%
      po("torch_ingress_num", id = "sepal"),
    po("select", id = "select_petal", selector = selector_grep("^Petal")) %>>%
      po("torch_ingress_num", id = "petal")
  )) %>>% nn("merge_cat") %>>% nn("head")
}

test_that("multiple ingress operators", {
  task = tsk("iris")
  learner = torch_learner(two_ingress_graph(), epochs = 1, batch_size = 32)

  learner$train(task)
  expect_set_equal(names(learner$network$shapes_in), c("sepal.input", "petal.input"))
  expect_set_equal(names(learner$dataset(task)$.getbatch(1)$x), c("sepal.input", "petal.input"))
  expect_class(learner$predict(task), "PredictionClassif")
})
batch_mean = function(ds, n) {
  as.numeric(ds$.getbatch(seq_len(n))$x[[1L]]$mean())
}

test_that("the stages of a preprocessing operator are respected", {
  task = tsk("lazy_iris")
  # doubling the features is easy to recognize in the tensors and does not change their shape
  po_augment = po("preproc_torch", id = "double",
    fn = crate(function(x) x * 2), stages = "train")
  graph = po_augment %>>% po("torch_ingress_ltnsr", shape = c(NA, 4)) %>>% nn("head")
  learner = torch_learner(graph, epochs = 1, batch_size = 32)
  learner$train(task)

  raw = batch_mean(torch_learner(po("torch_ingress_ltnsr") %>>% nn("head"),
    epochs = 1, batch_size = 32)$dataset(task), 10L)
  # `stages = "train"` means the transformation belongs to training only
  expect_equal(batch_mean(learner$dataset(task, stage = "train"), 10L), 2 * raw)
  expect_equal(batch_mean(learner$dataset(task), 10L), raw)
})

test_that("graph whose base learner is a LearnerTorch", {
  task = tsk("iris")
  mlp = lrn("classif.mlp", epochs = 1, batch_size = 32, neurons = 10,
    optimizer = t_opt("sgd", lr = 0.1), callbacks = t_clbk("history"))
  learner = as_learner_torch(po("scale") %>>% mlp)

  expect_class(learner, "GraphLearnerTorch")
  expect_equal(learner$id, "classif.graph")
  expect_equal(learner$task_type, "classif")
  expect_equal(learner$loss$id, "cross_entropy")
  expect_equal(learner$optimizer$id, "sgd")
  expect_equal(ids(learner$callbacks), "history")
  expect_equal(learner$param_set$values$classif.mlp.epochs, 1)

  # the dataset contains the features that the learner receives, i.e. the scaled ones
  ds = learner$dataset(task)
  x = ds$.getbatch(seq_len(task$nrow))$x[[1L]]
  expect_equal(x$shape, c(150, 4))
  expect_equal(as.numeric(x$mean()), 0, tolerance = 1e-5)
  # creating the dataset does not train the graph
  expect_null(learner$model)
  expect_true(is.null(learner$graph$pipeops$scale$state))

  learner$train(task)
  expect_class(learner$network, "nn_module")
  expect_class(learner$predict(task), "PredictionClassif")
  x_pred = learner$dataset(task, stage = "predict")$.getbatch(seq_len(task$nrow))$x[[1L]]
  expect_equal(as.numeric(x_pred$mean()), 0, tolerance = 1e-5)

  # a graph that is only the learner and a GraphLearner work as well
  expect_class(as_learner_torch(as_graph(mlp)), "GraphLearnerTorch")
  expect_equal(as_learner_torch(as_learner(po("scale") %>>% mlp))$optimizer$id, "sgd")

  expect_error(as_learner_torch(po("scale") %>>% lrn("classif.rpart")), "not all of its base learners")
})

mlp = function(id, ...) {
  lrn("classif.mlp", id = id, epochs = 1, batch_size = 32, neurons = 5, ...)
}

test_that("as_learner() returns a GraphLearnerTorch for graphs whose base learners are torch learners", {
  learner = lrn("classif.mlp")
  expect_equal(learner$graph_class, "GraphTorch")
  expect_error({learner$graph_class = "x"}, "read-only")
  expect_equal(po("torch_model_classif")$learner$graph_class, "GraphTorch")

  graph = simple_graph() %>>% po("torch_model_classif", epochs = 1, batch_size = 32)
  learner = as_learner(graph)
  expect_class(learner, "GraphLearnerTorch")
  # the arguments of as_learner() keep their meaning
  expect_identical(learner$graph, graph)
  expect_equal(learner$id, paste(graph$ids(sorted = TRUE), collapse = "."))
  learner = as_learner(po("scale") %>>% mlp("mlp"), clone = TRUE, id = "scaled_mlp", predict_type = "prob")
  expect_class(learner, "GraphLearnerTorch")
  expect_equal(learner$id, "scaled_mlp")
  expect_equal(learner$predict_type, "prob")
  expect_class(po("learner", po("scale") %>>% mlp("mlp"))$learner, "GraphLearnerTorch")

  # a base learner that is not a torch learner, also on another branch, gives a plain GraphLearner
  expect_false(test_class(as_learner(po("scale") %>>% lrn("classif.rpart")), "GraphLearnerTorch"))
  graph = ppl("branch", list(a = mlp("a"), b = lrn("classif.rpart", id = "b")))
  expect_false(test_class(as_learner(graph), "GraphLearnerTorch"))
})

test_that("branching between torch learners uses the selected branch", {
  task = tsk("iris")
  graph = ppl("branch", list(
    a = po("scale") %>>% mlp("a", optimizer = t_opt("sgd", lr = 0.1)),
    b = mlp("b", optimizer = t_opt("adam"), callbacks = t_clbk("history"))
  ))
  learner = as_learner(graph)
  expect_class(learner, "GraphLearnerTorch")
  x_mean = function(ds) as.numeric(ds$.getbatch(seq_len(task$nrow))$x[[1L]]$mean())

  learner$param_set$set_values(branch.selection = "a")
  expect_equal(learner$optimizer$id, "sgd")
  expect_equal(learner$callbacks, list())
  expect_equal(x_mean(learner$dataset(task)), 0, tolerance = 1e-5)

  learner$param_set$set_values(branch.selection = "b")
  expect_equal(learner$optimizer$id, "adam")
  expect_equal(ids(learner$callbacks), "history")
  expect_equal(x_mean(learner$dataset(task)), mean(as.matrix(task$data(cols = task$feature_names))),
    tolerance = 1e-5)
  learner$train(task)
  expect_class(learner$network, "nn_module")
  expect_equal(x_mean(learner$dataset(task, stage = "predict")), x_mean(learner$dataset(task, stage = "train")))

  # without a selection, there is no unique active torch learner, which only the methods complain about
  learner$param_set$set_values(branch.selection = to_tune())
  expect_error(learner$dataset(task), "several active base learners \\('a', 'b'\\)")
  expect_error(learner$optimizer, "several active base learners")
})

test_that("branching between graphs ending in a PipeOpTorchModel uses the selected branch", {
  task = tsk("iris")
  graph_b = po("torch_ingress_num") %>>% nn("head") %>>% po("torch_loss", "cross_entropy") %>>%
    po("torch_optimizer", "sgd", lr = 0.1)
  graph_b$update_ids(postfix = "_b")
  graph = ppl("branch", list(
    a = simple_graph() %>>% po("torch_model_classif", id = "model_a", epochs = 1, batch_size = 32),
    b = graph_b %>>% po("torch_model_classif", id = "model_b", epochs = 1, batch_size = 32)
  ))
  learner = as_learner(graph)
  expect_class(learner, "GraphLearnerTorch")

  learner$param_set$set_values(branch.selection = "a")
  expect_equal(learner$optimizer$id, "adam")
  expect_equal(names(learner$dataset(task)$.getbatch(1)$x), "torch_ingress_num.input")

  learner$param_set$set_values(branch.selection = "b")
  expect_equal(learner$optimizer$id, "sgd")
  expect_equal(names(learner$dataset(task)$.getbatch(1)$x), "torch_ingress_num_b.input")
  learner$train(task)
  expect_equal(names(learner$network$shapes_in), "torch_ingress_num_b.input")
  expect_equal(names(learner$dataset(task, stage = "predict")$.getbatch(1)$x), "torch_ingress_num_b.input")
})

test_that("an ensemble of torch learners is a GraphLearnerTorch, but has no unique network", {
  task = tsk("iris")
  learner = as_learner(gunion(list(mlp("a"), mlp("b"))) %>>% po("classifavg", innum = 2))
  expect_class(learner, "GraphLearnerTorch")
  expect_error(learner$dataset(task), "several active base learners")
  expect_error(learner$loss, "several active base learners")
  learner$train(task)
  expect_class(learner$predict(task), "PredictionClassif")
  expect_error(learner$network, "no unique")
})

test_that("nested GraphLearners whose base learner is a torch learner", {
  task = tsk("iris")
  petals = function() po("select", selector = selector_grep("^Petal"))
  inner_graph = po("scale") %>>% mlp("mlp", optimizer = t_opt("sgd", lr = 0.1))
  # a plain GraphLearner of such a graph is treated like a GraphLearnerTorch, see GraphLearner$graph_class
  for (inner in list(as_learner(inner_graph, clone = TRUE), GraphLearner$new(inner_graph))) {
    learner = as_learner(petals() %>>% inner)
    expect_class(learner, "GraphLearnerTorch")
    expect_equal(learner$optimizer$id, "sgd")
    # the features are first selected by the outer graph and then scaled by the inner one
    x = learner$dataset(task)$.getbatch(seq_len(task$nrow))$x[[1L]]
    expect_equal(x$shape, c(150, 2))
    expect_equal(as.numeric(x$mean()), 0, tolerance = 1e-5)
    learner$train(task)
    expect_class(learner$network, "nn_module")
    expect_equal(learner$dataset(task, stage = "predict")$.getbatch(1:3)$x[[1L]]$shape, c(3, 2))
  }

  inner = as_learner(simple_graph() %>>% po("torch_model_classif", epochs = 1, batch_size = 32))
  learner = as_learner(petals() %>>% inner)
  expect_class(learner, "GraphLearnerTorch")
  expect_equal(learner$loss$id, "cross_entropy")
  expect_equal(learner$dataset(task)$.getbatch(1:3)$x$torch_ingress_num.input$shape, c(3, 2))
})
