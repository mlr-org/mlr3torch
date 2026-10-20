test_that("PipeOpTorchIngressNumeric", {
  po_ingress = po("torch_ingress_num")
  dat = data.table(y = runif(10), x_cat = factor(letters[1:10]), x_lgl = TRUE, x_ord = ordered(letters[1:10]),
    x_num = runif(10), x_int = 1:10
  )
  task = as_task_regr(dat, target = "y")
  expect_po_ingress(po_ingress, task)
})

test_that("ingress fails with 0 features", {
  expect_error(
    po("torch_ingress_cat")$train(list(tsk("iris")))
  )
})

test_that("PipeOpTorchIngressCategorical", {
  po_ingress = po("torch_ingress_categ")
  dat = data.table(y = runif(10), x_cat = factor(letters[1:10]), x_lgl = TRUE, x_ord = ordered(letters[1:10]),
    x_num = runif(10), x_int = 1:10
  )
  task = as_task_regr(dat, target = "y")
  expect_po_ingress(po_ingress, task)
})

test_that("PipeOpTorchIngressImage", {
  po_ingress = po("torch_ingress_ltnsr")
  task = nano_imagenet()$cbind(data.frame(x1 = 1:10))
  expect_po_ingress(po_ingress, task)
})

test_that("PipeOpTorchIngressLazyTensor", {
  task = nano_mnist()
  po_ingress = po("torch_ingress_ltnsr")

  output = po_ingress$train(list(task))[[1L]]
  ds = task_dataset(task, output$ingress, target_batchgetter = target_batchgetter_classif_binary)

  batch = ds$.getbatch(1:2)
  expect_permutation(names(batch), c("x", "y", ".index"))
  expect_equal(names(batch$x), "torch_ingress_ltnsr.input")
  expect_class(batch$x[[1L]], "torch_tensor")
  expect_true(batch$x$torch_ingress_ltnsr.input$dtype == torch_float())
  expect_equal(batch$x$torch_ingress_ltnsr.input$shape, c(2, 1, 28, 28))

  task_old = task$clone()
  task$cbind(data.frame(row_id = 1:10, x_num = 1:10))
  expect_po_ingress(po_ingress, task)

  expect_error(po_ingress$param_set$set_values(shape = c(22, 4)))
  expect_error(po_ingress$param_set$set_values(shape = c(NA, 22, 4)), regexp = NA)
})

test_that("features must not contain missings for ingress, but can be imputed", {
  task = as_task_regr(data.table(y = 1:3, x = factor(c("a", NA, "b"))), target = "y")
  expect_error(po("torch_ingress_categ")$train(list(task)), "No missing values allowed")

  # as suggested in the documentation, missing values are encoded as a new level
  md = (po("imputeoor") %>>% po("torch_ingress_categ"))$train(task)[[1L]]
  ingress = md$ingress[[1L]]
  batch = ingress$batchgetter(md$task$data(cols = ingress$features(md$task)))
  expect_equal(as.integer(batch[, 1L]), c(1L, 3L, 2L))
})

test_that("shape of lazy tensor ingress can be inferred", {
  po_ingress = po("torch_ingress_ltnsr", shape = "infer")
  out = po_ingress$train(list(nano_dogs_vs_cats()))[[1L]]
  expect_equal(out$pointer_shape, c(NA, 3, 280, 300))
})

test_that("error message unknown shapes", {
  task = po("augment_random_crop", size = c(100, 100))$train(list(nano_imagenet()))[[1L]]
  obj = po("torch_ingress_ltnsr")
  expect_error(obj$train(list(task)), "see its documentation")
})

test_that("allow for flexible shapes", {
  task =
  ingress = po("torch_ingress_ltnsr", shape = c(NA, NA))
})

test_that("prediction uses the training order of the features: torch_ingress_num", {
  task = as_task_regr(data.table(y = rnorm(20), x1 = rnorm(20), x2 = rnorm(20, mean = 10)), target = "y")
  learner = as_learner(po("torch_ingress_num") %>>% nn("head") %>>% po("torch_loss", "mse") %>>%
    po("torch_optimizer", "adam") %>>% po("torch_model_regr", epochs = 1L, batch_size = 10L))
  learner$train(task)
  expect_equal(learner$predict(reverse_features(task))$response, learner$predict(task)$response)
})

test_that("prediction uses the training order of the features: torch_ingress_categ", {
  # the features have different cardinalities, so their codes index different blocks of the embedding
  task = as_task_regr(data.table(
    y = rnorm(20), a = factor(rep(c("p", "q"), 10)), b = factor(rep(c("r", "s", "t", "u"), 5))
  ), target = "y")
  learner = as_learner(po("torch_ingress_categ") %>>% nn("tokenizer_categ", d_token = 2L) %>>% nn("flatten") %>>%
    nn("head") %>>% po("torch_loss", "mse") %>>% po("torch_optimizer", "adam") %>>%
    po("torch_model_regr", epochs = 1L, batch_size = 10L))
  learner$train(task)
  expect_equal(learner$predict(reverse_features(task))$response, learner$predict(task)$response)
})
