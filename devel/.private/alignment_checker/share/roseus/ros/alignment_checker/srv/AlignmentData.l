;; Auto-generated. Do not edit!


(when (boundp 'alignment_checker::AlignmentData)
  (if (not (find-package "ALIGNMENT_CHECKER"))
    (make-package "ALIGNMENT_CHECKER"))
  (shadow 'AlignmentData (find-package "ALIGNMENT_CHECKER")))
(unless (find-package "ALIGNMENT_CHECKER::ALIGNMENTDATA")
  (make-package "ALIGNMENT_CHECKER::ALIGNMENTDATA"))
(unless (find-package "ALIGNMENT_CHECKER::ALIGNMENTDATAREQUEST")
  (make-package "ALIGNMENT_CHECKER::ALIGNMENTDATAREQUEST"))
(unless (find-package "ALIGNMENT_CHECKER::ALIGNMENTDATARESPONSE")
  (make-package "ALIGNMENT_CHECKER::ALIGNMENTDATARESPONSE"))

(in-package "ROS")





(defclass alignment_checker::AlignmentDataRequest
  :super ros::object
  :slots (_score ))

(defmethod alignment_checker::AlignmentDataRequest
  (:init
   (&key
    ((:score __score) (make-array 0 :initial-element 0.0 :element-type :float))
    )
   (send-super :init)
   (setq _score __score)
   self)
  (:score
   (&optional __score)
   (if __score (setq _score __score)) _score)
  (:serialization-length
   ()
   (+
    ;; float64[] _score
    (* 8    (length _score)) 4
    ))
  (:serialize
   (&optional strm)
   (let ((s (if strm strm
              (make-string-output-stream (send self :serialization-length)))))
     ;; float64[] _score
     (write-long (length _score) s)
     (dotimes (i (length _score))
       (sys::poke (elt _score i) (send s :buffer) (send s :count) :double) (incf (stream-count s) 8)
       )
     ;;
     (if (null strm) (get-output-stream-string s))))
  (:deserialize
   (buf &optional (ptr- 0))
   ;; float64[] _score
   (let (n)
     (setq n (sys::peek buf ptr- :integer)) (incf ptr- 4)
     (setq _score (instantiate float-vector n))
     (dotimes (i n)
     (setf (elt _score i) (sys::peek buf ptr- :double)) (incf ptr- 8)
     ))
   ;;
   self)
  )

(defclass alignment_checker::AlignmentDataResponse
  :super ros::object
  :slots (_aligned ))

(defmethod alignment_checker::AlignmentDataResponse
  (:init
   (&key
    ((:aligned __aligned) 0.0)
    )
   (send-super :init)
   (setq _aligned (float __aligned))
   self)
  (:aligned
   (&optional __aligned)
   (if __aligned (setq _aligned __aligned)) _aligned)
  (:serialization-length
   ()
   (+
    ;; float64 _aligned
    8
    ))
  (:serialize
   (&optional strm)
   (let ((s (if strm strm
              (make-string-output-stream (send self :serialization-length)))))
     ;; float64 _aligned
       (sys::poke _aligned (send s :buffer) (send s :count) :double) (incf (stream-count s) 8)
     ;;
     (if (null strm) (get-output-stream-string s))))
  (:deserialize
   (buf &optional (ptr- 0))
   ;; float64 _aligned
     (setq _aligned (sys::peek buf ptr- :double)) (incf ptr- 8)
   ;;
   self)
  )

(defclass alignment_checker::AlignmentData
  :super ros::object
  :slots ())

(setf (get alignment_checker::AlignmentData :md5sum-) "201adcad5ab362e7388211b91d872296")
(setf (get alignment_checker::AlignmentData :datatype-) "alignment_checker/AlignmentData")
(setf (get alignment_checker::AlignmentData :request) alignment_checker::AlignmentDataRequest)
(setf (get alignment_checker::AlignmentData :response) alignment_checker::AlignmentDataResponse)

(defmethod alignment_checker::AlignmentDataRequest
  (:response () (instance alignment_checker::AlignmentDataResponse :init)))

(setf (get alignment_checker::AlignmentDataRequest :md5sum-) "201adcad5ab362e7388211b91d872296")
(setf (get alignment_checker::AlignmentDataRequest :datatype-) "alignment_checker/AlignmentDataRequest")
(setf (get alignment_checker::AlignmentDataRequest :definition-)
      "float64[] score # Service request
---
float64 aligned # Service reply

")

(setf (get alignment_checker::AlignmentDataResponse :md5sum-) "201adcad5ab362e7388211b91d872296")
(setf (get alignment_checker::AlignmentDataResponse :datatype-) "alignment_checker/AlignmentDataResponse")
(setf (get alignment_checker::AlignmentDataResponse :definition-)
      "float64[] score # Service request
---
float64 aligned # Service reply

")



(provide :alignment_checker/AlignmentData "201adcad5ab362e7388211b91d872296")


